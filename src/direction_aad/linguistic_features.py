"""Linguistic features per ear talker -> cache/direction_aad/linguistic.npz (+ transcripts json).

Per ear channel (0 = left talker, 1 = right talker) of every presented mixture:
  Whisper-small (zh) transcription with per-character timestamps; a character span > 0.6 s (a pause absorbed by
  the aligner) gets onset = end - 0.2 s; every onset is snapped to the strongest acoustic onset within +-80 ms.
  jieba word segmentation; a Chinese GPT-2 (uer/gpt2-chinese-cluecorpussmall, character tokens) gives
  per-character surprisal -log p(c | previous characters) and hidden states.
Features at 64 Hz (3840 frames), impulses at onsets:
  0 char_onset        1
  1 char_surprisal    surprisal (z-scored over the corpus)
  2 word_onset        1
  3 word_surprisal    sum of its characters' surprisal (z-scored)
  4 word_dissimilarity 1 - corr(word vector, mean of the previous 10 word vectors) (z-scored)
Run from the project root:  .venv/bin/python -m src.direction_aad.linguistic_features
"""

import json
from pathlib import Path

import jieba
import numpy as np
from opencc import OpenCC
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = ROOT / "dataset/audio"
OUT = ROOT / "cache/direction_aad/linguistic.npz"
TRANSCRIPTS = ROOT / "cache/direction_aad/transcripts.json"
FS, FRAMES, SR = 64, 3840, 16000
NAMES = ("char_onset", "char_surprisal", "word_onset", "word_surprisal", "word_dissimilarity")
ASR_MODEL = "openai/whisper-small"
LM_MODEL = "uer/gpt2-chinese-cluecorpussmall"


T2S = OpenCC("t2s")
PIECE_S = 20                                              # transcribe pieces of ~20 s, cut at the quietest point


def is_han(ch):
    return "一" <= ch <= "鿿" or ch.isdigit()


def cut_points(x):
    """Split 60 s into pieces under 30 s at the quietest 50 ms near 20 s and 40 s (+-3 s)."""
    hop = SR // 20
    e = np.sqrt(np.add.reduceat(x ** 2, np.arange(0, len(x), hop)) / hop)
    cuts = []
    for c in range(PIECE_S, int(len(x) / SR) - 5, PIECE_S):
        lo, hi = (c - 3) * 20, (c + 3) * 20
        cuts.append((lo + int(np.argmin(e[lo:hi]))) * hop)
    return [0, *cuts, len(x)]


def transcribe(asr, x):
    """Whisper per piece (no internal chunking), timestamps shifted to the stream, Traditional -> Simplified."""
    chunks = []
    bounds = cut_points(x)
    for a, b in zip(bounds[:-1], bounds[1:]):
        out = asr({"raw": x[a:b].copy(), "sampling_rate": SR}, return_timestamps="word",
                  generate_kwargs={"language": "zh", "task": "transcribe"})
        for ch in out["chunks"]:
            s, e = ch["timestamp"]
            chunks.append(dict(text=T2S.convert(ch["text"]),
                               timestamp=(None if s is None else s + a / SR, None if e is None else e + a / SR)))
    return chunks


def acoustic_onsets(x):
    """Unfiltered onset strength at 64 Hz: positive derivative of compressed frame energy."""
    hop = SR // FS
    e = np.sqrt(np.add.reduceat(x[: FRAMES * hop] ** 2, np.arange(0, FRAMES * hop, hop)) / hop) ** 0.6
    return np.maximum(np.diff(e, prepend=e[0]), 0)


def characters(chunks, onset_strength):
    """Whisper chunks -> list of (char, onset_s) with pause correction and onset snapping."""
    out = []
    for chunk in chunks:
        start, end = chunk["timestamp"]
        chars = [c for c in chunk["text"] if is_han(c)]
        if not chars or start is None:
            continue
        end = end if end is not None else start + 0.25 * len(chars)
        if (end - start) / len(chars) > 0.6:
            start = max(start, end - 0.2 * len(chars))
        step = (end - start) / len(chars)
        for i, c in enumerate(chars):
            t = start + i * step
            f = int(round(t * FS))
            lo, hi = max(0, f - 5), min(FRAMES, f + 6)
            if hi > lo:
                f = lo + int(np.argmax(onset_strength[lo:hi]))
            out.append((c, f / FS))
    return out


@torch.no_grad()
def lm_scores(text, tok, lm, device):
    """Per-character surprisal and hidden state for a Han-only string (BERT-style char tokenizer)."""
    ids = tok.convert_tokens_to_ids(list(text))
    cls = tok.cls_token_id
    surprisal, hidden = [], []
    for s in range(0, len(ids), 400):                         # windows with 100 characters of left context
        ctx = ids[max(0, s - 100):s]
        seq = torch.tensor([[cls] + ctx + ids[s:s + 400]], device=device)
        out = lm(seq, output_hidden_states=True)
        logp = torch.log_softmax(out.logits[0, :-1].float(), -1)
        tgt = seq[0, 1:]
        sur = -logp.gather(1, tgt[:, None])[:, 0]
        n0 = len(ctx)
        surprisal.extend(sur[n0:].tolist())
        hidden.append(out.hidden_states[-1][0, 1 + n0:].float().cpu().numpy())
    return np.array(surprisal), np.concatenate(hidden)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    listens = json.loads((ROOT / "cache/Encoder_NODE/listens.json").read_text())
    mixes = sorted({row["mix_file"] for row in listens})
    asr = pipeline("automatic-speech-recognition", model=ASR_MODEL, device=device,
                   torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    tok = AutoTokenizer.from_pretrained(LM_MODEL)
    lm = AutoModelForCausalLM.from_pretrained(LM_MODEL).to(device).eval()
    raw, transcripts = {}, {}
    for mix in mixes:
        wav, sr = sf.read(AUDIO_DIR / mix.replace("mix_", "mixed_"), dtype="float32")
        assert sr == SR and wav.shape[1] == 2
        streams = []
        for ch in (0, 1):
            chars = characters(transcribe(asr, wav[:, ch]), acoustic_onsets(wav[:, ch]))
            text = "".join(c for c, _ in chars)
            sur, hid = lm_scores(text, tok, lm, device)
            words, pos = [], 0
            for w in jieba.cut(text):
                words.append((pos, pos + len(w)))
                pos += len(w)
            streams.append(dict(chars=chars, text=text, sur=sur, hid=hid, words=words))
        raw[mix] = streams
        transcripts[mix] = [s["text"] for s in streams]
        print(f"{mix}: {len(streams[0]['chars'])} / {len(streams[1]['chars'])} characters", flush=True)

    all_char = np.concatenate([s["sur"] for v in raw.values() for s in v])
    feats_out, word_sur_all, dis_all = {}, [], []
    for mix, streams in raw.items():                          # word-level values, then corpus z-scores
        for s in streams:
            vecs = np.stack([s["hid"][a:b].mean(0) for a, b in s["words"]])
            s["word_sur"] = np.array([s["sur"][a:b].sum() for a, b in s["words"]])
            dis = np.zeros(len(vecs))
            for i in range(1, len(vecs)):
                ctx = vecs[max(0, i - 10):i].mean(0)
                dis[i] = 1 - np.corrcoef(vecs[i], ctx)[0, 1]
            s["word_dis"] = dis
            word_sur_all.append(s["word_sur"])
            dis_all.append(dis[1:])
    z = lambda x, ref: (x - ref.mean()) / ref.std()
    ws, ds = np.concatenate(word_sur_all), np.concatenate(dis_all)
    for mix, streams in raw.items():
        arr = np.zeros((2, len(NAMES), FRAMES), dtype=np.float32)
        for ch, s in enumerate(streams):
            onsets = np.array([int(round(t * FS)) for _, t in s["chars"]]).clip(0, FRAMES - 1)
            np.add.at(arr[ch, 0], onsets, 1.0)
            np.add.at(arr[ch, 1], onsets, z(s["sur"], all_char))
            w_on = onsets[[a for a, _ in s["words"]]]
            np.add.at(arr[ch, 2], w_on, 1.0)
            np.add.at(arr[ch, 3], w_on, z(s["word_sur"], ws))
            np.add.at(arr[ch, 4], w_on, z(s["word_dis"], ds))
        feats_out[mix] = arr
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, names=np.array(NAMES), **feats_out)
    TRANSCRIPTS.write_text(json.dumps(transcripts, ensure_ascii=False, indent=1))
    n = [len(s["chars"]) for v in raw.values() for s in v]
    print(f"-> {OUT} | {len(feats_out)} mixtures, characters per 60 s stream: mean {np.mean(n):.0f} "
          f"(min {min(n)}, max {max(n)})")


if __name__ == "__main__":
    main()
