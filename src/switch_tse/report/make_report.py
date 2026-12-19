"""switch_tse report -> Docs/TSE_switching_module.pdf: design (version 2), version 1 and version 2 results (filled
from the result files as runs finish).

    ~/.venvs/docs/bin/python src/switch_tse/report/make_report.py      (needs python-docx, matplotlib, LibreOffice)
"""
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import datetime
import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
PDF = ROOT / "Docs" / "TSE_switching_module.pdf"
FIG = ROOT / "results" / "switch_tse" / "report" / "diagram.png"
R2 = ROOT / "results" / "switch_tse" / "v2"
K2 = ROOT / "checkpoints" / "switch_tse" / "v2"
subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("diagram.py"))], check=True)


def jload(path):
    try:
        return json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return None

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.2))

st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.12
for name, size, before in (("Title", 20, 0), ("Heading 1", 14, 14), ("Heading 2", 12, 10)):
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold = "Calibri", Pt(size), True
    s.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
    s.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(6)
    s.paragraph_format.keep_with_next = True


def para(text, bold_lead=None, align=None, italic=False, size=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    return p


def bullet(text, bold_lead=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_lead:
        p.add_run(bold_lead).bold = True
    p.add_run(text)
    return p


def formula(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.name, r.font.size = "Cambria Math", Pt(11)
    return p


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(header, rows, widths_cm):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        c.paragraphs[0].add_run(h).bold = True
        shade(c, "E7F1FB")
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            if isinstance(val, tuple):            # (bold part, normal part)
                p.add_run(val[0]).bold = True
                p.add_run(val[1])
            else:
                p.add_run(val)
    t.autofit = False
    grid = t._tbl.tblGrid
    for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths_cm[i] * 567)))
    for i, w in enumerate(widths_cm):
        t.columns[i].width = Cm(w)
    for row in t.rows:
        for i, w in enumerate(widths_cm):
            row.cells[i].width = Cm(w)
            for p in row.cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    r.font.size = Pt(10)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t

def pct(x):
    return f"{100 * x:.1f} %"


def db(x):
    return f"{x:+.2f} dB"


def pending(what):
    para(f"Pending: {what}.", italic=True)


# ------------------------------------------------------------------ title
doc.add_paragraph("Switching module inside the TSE block", style="Title")
para("EEG-guided target speaker extraction on the AASD dataset · first written 8 December 2026 · updated "
     f"{datetime.datetime.now():%d %B %Y, %H:%M}", italic=True, size=10)

# ------------------------------------------------------------------ 1
doc.add_heading("1. Purpose", level=1)
para("This document describes the TSE module (block 4 of the system diagram) with a switching module inside it, so "
     "that the extracted talker follows the listener's attention switches. At every step the switching module decides "
     "whether the listener still attends the talker being extracted or has moved to the other one, and it steers a "
     "generative extractor accordingly. The extractor produces only the attended talker [13]; it never separates both "
     "talkers first and then picks one.")
para("The system uses one EEG encoder and one audio encoder-decoder pair. The EEG encoder is NODE_V2 (block 1), in an "
     "adapted copy inside the pipeline (src/switch_tse/eeg.py; the original NODE_V2 is not changed). It gives the EEG "
     "embedding e(t), which its matcher compares with speech, and the switch hazard h(t). The audio side is the DAC "
     "codec [10]: its encoder gives the mixture latents and the talker memory, its decoder the output.")
para("Two versions were tested. Version 1 is the first implementation; version 2 is the system after all changes "
     "that followed from its analysis (Section 6.1). Sections 2 to 4 describe version 2.")

# ------------------------------------------------------------------ 2
land = doc.add_section(WD_SECTION.NEW_PAGE)
land.orientation = WD_ORIENT.LANDSCAPE
land.page_width, land.page_height = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(land, side, Cm(2.0))
doc.add_heading("2. Block diagram of the TSE module", level=1)
doc.add_picture(str(FIG), width=Cm(25.0))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
para("Figure 1. TSE module, version 2. Grey blocks exist in the system diagram, blue blocks are the switching parts. "
     "Every path is causal: the module only uses EEG and audio up to the current time.", italic=True, size=9.5)

# ------------------------------------------------------------------ 3
port = doc.add_section(WD_SECTION.NEW_PAGE)
port.orientation = WD_ORIENT.PORTRAIT
port.page_width, port.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(port, side, Cm(2.2))
doc.add_heading("3. How the method works", level=1)
para("All audio is loudness-normalised first: each talker is scaled to the same active-speech level (−28 dB re full "
     "scale) and the mixture is re-made as their sum. The released files are up to 7 dB unbalanced, and without this "
     "step the louder talker steered both the memory and the EEG evidence.")

doc.add_heading("3.1 Matching margin", level=2)
para("The matching margin m(t) asks which of two streams the EEG follows: the extracted speech ŝ or the remainder "
     "x − ŝ (x is the mixture). NODE_V2's speech tower turns the 28-band log-Mel spectrogram of each stream into a "
     "64-dimensional embedding at 64 Hz, and its matcher compares it with e(t) by Pearson correlation over the last "
     "2 s, with learned weights over lags of 0 to 0.5 s [7]:")
formula("m(t) = r(e, speech of ŝ) − r(e, speech of x − ŝ)")
para("A positive margin means the EEG still follows the extracted talker.")

doc.add_heading("3.2 Stay/switch filter", level=2)
para("The filter keeps π(t), the probability that the listener now attends the other talker, up to date. It is a "
     "hidden semi-Markov filter [4] whose two states are “stay” and “switch” (a mono mixture has no left or right). It "
     "combines how long attention has already stayed (a dwell prior learned from the training labels; segments last "
     "9.8 s on average), the EEG hazard h(t) (when attention is likely to move) and the margin m(t) (whether the EEG "
     "still follows the current talker):")
formula("logit s(t) = logit h₀(age) + w_h · h(t),    evidence = β · m(t)")
para("π(t) is updated with the forward recursion, so it only uses past and present data. When π(t) passes a threshold "
     "θ, the module commits a switch and π(t) becomes 1 − π(t). θ, the refractory time and the weights are fitted on "
     "the validation listens.")

doc.add_heading("3.3 Talker memory", level=2)
para("The memory tells the generator whom to extract. It is the DAC latents of 3 s of that talker (150 frames). "
     "While the module stays, the memory is the last 3 s of the output ŝ; when it commits a switch, the memory becomes "
     "the last 3 s of the remainder x − ŝ, which holds the other talker, and it is not refreshed for 2 s while the "
     "output moves to the new talker. The memory starts as one of the two talkers of a probe extraction of the first "
     "4 s, chosen at random, so the start favours neither talker.")

doc.add_heading("3.4 Generator", level=2)
para("The generator is a conditional flow-matching model [8] on DAC latents, as NeuroCodec does for EEG-guided "
     "extraction [11]: a transformer of 12 blocks (width 640, 94 M parameters) that transports the mixture latents to "
     "the target talker's latents in 8 Euler steps. It reads the memory with an attentive-statistics pooling "
     "(attention weights over the 150 frames, weighted mean and standard deviation), which conditions every block. "
     "During training the condition is sometimes dropped and the target is then the mixture, so the model also learns "
     "a “null” prediction; classifier-free guidance [9] combines the two. The fused features F(t) of the system "
     "diagram are not used, because NODE_V2's fusion probe found no attention information in them.")

doc.add_heading("3.5 Learned refiner", level=2)
para("DAC alone limits SI-SDR to about +6.8 dB, because the decoder re-synthesises the waveform. The refiner keeps the "
     "mixture's own waveform instead: a small time-frequency network (0.4 M parameters) predicts a complex mask that "
     "is applied to the mixture's STFT. It reads the mixture, the decoded output and the remainder, and it is "
     "conditioned on the pooled memory. It starts from the fixed mask |ŝ| / (|ŝ| + |x − ŝ|) and is trained with "
     "−SI-SDR. Only the attended talker comes out; nothing else is extracted or gated.")

doc.add_heading("3.6 Confidence-gated output", level=2)
formula("output = (1 − w(t)) · x + w(t) · ŝ,    w(t) = max(0, 1 − 2π(t))^γ")
para("w(t) is the confidence that the talker in memory is the attended one. When the filter is unsure, the output "
     "moves toward the mixture, which is safer than extracting the wrong talker. The feedback (margin and memory) always "
     "uses the extracted ŝ, not the gated output.")

doc.add_heading("3.7 Training", level=2)
bullet(" The pipeline's copy of NODE_V2 is loaded from the trained run. Its speech tower, matcher and heads can be "
       "trained further with the switching loss (Stage 1); the evidence used in the closed loop is chosen on the "
       "validation listens.", "Switching.")
bullet(" Flow-matching loss on random 4 s crops of the training stimuli with a random target talker, then an extra "
       "loss on the decoded waveform (multi-resolution Mel distance and SI-SDR, through the frozen DAC decoder). Training "
       "memories are 3 s of the target talker that do not overlap the crop, with up to 0.3 × the other talker mixed in "
       "and a random gain, as an imperfect output would give. (The network was first trained with an ECAPA memory and then "
       "fine-tuned with the DAC memory.)", "Generator.")
bullet(" −SI-SDR on generator outputs of the training stimuli, sometimes with a little of the other talker added.",
       "Refiner.")

# ------------------------------------------------------------------ 4
doc.add_heading("4. Options for each part", level=1)
table(["Part", "Options", "Chosen and why"], [
    ("Generator",
     "A. Conditional flow matching on codec latents.\nB. Mask estimator on the mixture encoding.",
     ("A. ", "Generative, and it can hedge toward the mixture through guidance. The learned refiner adds a mask on "
             "the mixture after it, for SI-SDR.")),
    ("Talker memory",
     "A. Self-enrollment from the output and the remainder.\nB. Two speaker slots from clustering the mixture over a "
     "long buffer.",
     ("A. ", "Causal and needs only the mixture and EEG. B is more stable but adds seconds of delay.")),
    ("Memory representation",
     "A. DAC latents with a learned pooling.\nB. A separate speaker encoder (ECAPA-TDNN [12]).",
     ("A. ", "One audio encoder-decoder pair. Version 1 used B; with the true switch times it kept the right talker "
             "in 99 % of segments, so B is the reference for A.")),
    ("Switch evidence",
     "A. EEG hazard h(t) only.\nB. Matching margin m(t) only.\nC. Both.",
     ("C. ", "The hazard says when attention moves but not to which talker; the margin says which talker but is weak.")),
    ("How the decision acts",
     "A. Hard memory swap plus confidence-gated output.\nB. Soft blend of the two memories.",
     ("A. ", "A blended memory can produce a voice that is neither talker; with A, uncertainty moves the output "
             "toward the real mixture.")),
], [3.2, 6.0, 7.4])

# ------------------------------------------------------------------ 5: version 1
doc.add_heading("5. Version 1", level=1)
para("The first implementation had no loudness normalisation, started the memory from the mixture, used an ECAPA-TDNN "
     "speaker embedding [12] as the memory, NODE_V2's matcher as loaded and a 41 M-parameter generator with 8 sampling "
     "steps and no refiner. All results are on the 144 test listens (8 test stimuli, 18 subjects). SI-SDR is measured "
     "at 8 kHz per true attention segment after 4 s (870 segments) against the attended talker; the mixture scores "
     "0.07 dB. There are 5.1 true switches per trial.")
table(["Test", "Result"], [
    ("Switching, perfect extractor (clean talkers)", "memory accuracy 51.6 %, Sw-F1 0.110, 0.7 switches per trial; "
     "gated SI-SDRi +0.23 dB (true labels: +17.0 dB)"),
    ("Generator, correct memory (w = 1)", "SI-SDRi −0.51 dB, right talker in 99.6 % of windows"),
    ("Closed loop, hard", "SI-SDRi −7.81 dB, right talker in 49.1 % of segments"),
    ("Closed loop, confidence-gated", "SI-SDRi −0.22 dB (mean guidance weight 0.15)"),
    ("Closed loop, true memory", "SI-SDRi −0.95 dB"),
], [6.2, 10.4])
para("What version 1 showed:")
bullet(" The pipeline runs causally on whole trials with one EEG encoder, and the gate kept the output near the "
       "mixture instead of extracting the wrong talker.", "The design works end to end.")
bullet(" The memory switched 0.3 times per trial against 5.1 true switches; the matching evidence (about 55 % per 2 s "
       "window) was too weak for the filter to act on. The memory also locked onto the louder left talker.",
       "Switching was at chance.")
bullet(" Even with the true memory the output was below the mixture: generation artifacts, not the other talker, "
       "limited SI-SDR.", "The generator was too weak.")

# ------------------------------------------------------------------ 6: version 2
doc.add_heading("6. Version 2", level=1)
doc.add_heading("6.1 Changes from version 1", level=2)
bullet(" Both talkers at the same level (Section 3).", "Loudness normalisation.")
bullet(" The memory starts as a random one of the two talkers (Section 3.3).", "Neutral start.")
bullet(" 94 M instead of 41 M parameters, longer training, the waveform loss, and 8 Euler steps chosen on validation "
       "(against 16 and 32).", "Stronger generator.")
bullet(" DAC latents with a learned pooling instead of ECAPA (Section 3.3): one audio encoder-decoder pair.",
       "DAC-only memory.")
bullet(" A learned mask on the mixture's STFT after the decoder (Section 3.5), because DAC alone caps SI-SDR at about "
       "+6.8 dB.", "Learned refiner.")
bullet(" The matcher was trained with the switching loss before the generator. It overfitted the 44 training "
       "stimuli, so the closed loop uses the evidence with the lower validation log-loss: the NODE_V2 copy as loaded.",
       "Two-stage training.")

rf = jload(R2 / "test_clean_refiner_dac.json")
doc.add_heading("6.2 Extraction with a correct memory", level=2)
if rf:
    para(f"Test stimuli, 4 s windows every 2 s, both talkers ({rf['n']} windows), memory = 3 s of the target talker "
         f"from a part of the stimulus that does not overlap the window. Mixture: SI-SDR {db(rf['mixture']['si_sdr'])}, "
         f"STOI {rf['mixture']['stoi']:.3f}, PESQ {rf['mixture']['pesq']:.2f}.")
    table(["Output", "SI-SDR", "SI-SDRi", "STOI", "PESQ", "Right talker"],
          [(n, db(rf[k]["si_sdr"]), db(rf[k]["si_sdri"]), f"{rf[k]['stoi']:.3f}", f"{rf[k]['pesq']:.2f}",
            pct(rf[k]["acc"])) for k, n in (("gen", "generator (DAC decoder)"), ("pf1", "+ fixed mask"),
                                            ("refiner", "+ learned refiner (version 2)"))],
          [5.2, 2.1, 2.1, 1.8, 1.8, 2.4])
else:
    pending("the test with a correct memory (DAC-memory generator and learned refiner, running tonight)")

sw = jload(R2 / "switch_oracle_node_pretrained_node.json")
doc.add_heading("6.3 Switching with a perfect extractor", level=2)
if sw:
    para("The generator is replaced by the clean talkers, so only the switching decisions are tested; output = "
         "(1 − w) · mixture + w · memory talker. Evidence: the NODE_V2 copy as loaded (chosen on validation).")
    rows = []
    for k, n in (("HSMM (no EEG hazard)", "dwell prior only"), ("Stay/switch filter + EEG hazard", "stay/switch filter"),
                 ("Window sign (2 s margin)", "sign of each 2 s margin"), ("Oracle labels", "true labels")):
        d = sw[k]["decisions"]
        rows.append((n, pct(d["acc"]), f"{d['sw_f1']:.3f}", f"{d['switches_per_trial']:.1f}",
                     f"{d['false_per_trial']:.1f}", db(sw[k]["oracle_hard"]["si_sdri"])))
    table(["Decision layer", "Memory accuracy", "Sw-F1", "Switches / trial", "False / trial", "Hard SI-SDRi"], rows,
          [4.6, 2.6, 1.6, 2.4, 2.2, 2.6])


def loop_table_doc(res):
    names = [("hard", "hard (w = 1), generator only"), ("hard_rf", "hard + learned refiner"),
             ("gated_rf", "confidence-gated + learned refiner"), ("oracle_rf", "true memory + learned refiner"),
             ("gated", "confidence-gated, generator only"), ("oracle", "true memory, generator only")]
    mx, d = res["mixture"], res["decisions"]
    para(f"Whole test listens streamed in 1 s blocks ({res['n']} attention segments); mixture SI-SDR "
         f"{db(mx['si_sdr'])}, STOI {mx['stoi']:.3f}, PESQ {mx['pesq']:.2f}.")
    table(["Output", "SI-SDR", "SI-SDRi", "STOI", "PESQ", "Right talker"],
          [(n, db(res[k]["si_sdr"]), db(res[k]["si_sdri"]), f"{res[k]['stoi']:.3f}", f"{res[k]['pesq']:.2f}",
            pct(res[k]["acc"]) if "acc" in res[k] else "–") for k, n in names if k in res],
          [5.6, 2.0, 2.0, 1.7, 1.7, 2.4])
    para(f"Memory accuracy {pct(d['acc'])}; {d['switches_per_trial']:.1f} switches per trial against "
         f"{d['true_per_trial']:.1f} true; Sw-F1 {d['sw_f1']:.3f}; mean guidance weight {res.get('mean_w', 0):.2f}.")


lp = jload(R2 / "test_loop_memgen_best_dacmem_refiner.json")
doc.add_heading("6.4 Closed loop", level=2)
if lp:
    loop_table_doc(lp)
    d = lp["decisions"]
    bullet(f" With the true memory the refiner gives {db(lp['oracle_rf']['si_sdri'])} over whole listens (against "
           f"{db(lp['oracle_pf']['si_sdri'])} with the fixed post-filter). This is less than the "
           f"{db(rf['refiner']['si_sdri']) if rf else '+10.5 dB'} on separate 4 s windows: streaming keeps only the newest "
           "second of each window, which has no later context (the likely reason).", "The extractor works.")
    bullet(f" The memory follows the attended talker {pct(d['acc'])} of the time. The filter commits "
           f"{d['switches_per_trial']:.1f} times per trial against {d['true_per_trial']:.1f} true switches, and "
           f"{d['false_per_trial']:.1f} of these are false, so the hard outputs lose on wrong-talker segments.",
           "The switching is at chance.")
    bullet(f" The gate sees that the decisions are uncertain and keeps the guidance weight low (mean "
           f"{lp['mean_w']:.2f}), so the gated output stays close to the mixture "
           f"({db(lp['gated']['si_sdri'])} SI-SDRi). Better extraction cannot raise this number until the memory is right "
           "more often (Section 6.5).", "The gate protects the output but cannot add to it.")
else:
    pending("the closed loop of version 2 (queued after the refiner; about 23:30 tonight)")

# ------------------------------------------------------------------ 6.5 diagnosis
dg = jload(R2 / "diagnosis.json")
doc.add_heading("6.5 Why switching stays at chance", level=2)
if dg:
    e = dg["evidence"]["node_pretrained"]
    i10, i20 = e["integration"]["10s"]["test"], e["integration"]["20s"]["test"]
    pt, ph = e["parity_true"]["test"], e["parity_hazard"]
    bullet(f" Per 2 s window the matching margin reaches AUC {e['train']['auc']:.2f} on the training stimuli but "
           f"{e['test']['auc']:.2f} on new ones, for every subject ({min(e['subjects'].values()):.2f} to "
           f"{max(e['subjects'].values()):.2f}). Averaged over one attention state it improves slowly (AUC "
           f"{i10['auc']:.2f} over 10 s, {i20['auc']:.2f} over 20 s), but segments last about 10 s.",
           "The “which talker” evidence is weak on new stimuli.")
    bullet(" A linear matcher on the same encoder, which cannot memorise speech, overfits far less but is no better on "
           "new stimuli (test AUC 0.551 against 0.548): about 0.55 per 2 s window is what the EEG carries about the "
           "attended voice with envelope matching.", "It is not overfitting alone.")
    bullet(f" Attention changes side at 97 % of switches, so with the true switch times the margin can be summed over "
           f"the whole trial: {pct(pt['acc'])} accuracy. NODE_V2's hazard rises after switches (AUC "
           f"{e['hazard_auc']:.2f}) but finds only {ph['switches_per_trial']:.1f} of 5.1 switches per trial, and each "
           f"miss inverts the later decisions ({pct(ph['acc'])} with detected switches).", "Switch timing is the second loss.")
    lpd = dg.get("loop", {}).get("test_loop_memgen_best_dacmem_refiner.json")      # version 2 loop only
    k = next((k for k in ("hard_rf", "hard_pf", "hard") if lpd and k in lpd), None)
    if k:
        bullet(f" A right segment gains {lpd[k]['right']:+.1f} dB and a wrong one costs {lpd[k]['wrong']:+.1f} dB, so the "
               f"memory must be right in at least {pct(lpd[k]['break_even'])} of segments before hard extraction beats "
               "the mixture.", "Hard extraction needs high accuracy.")
sm, sf = jload(R2 / "sidemap_oracle.json"), jload(R2 / "sidemap_fctside_oracle.json")
lm = jload(R2 / "linmatch.json")
v2sw = jload(R2 / "switch_oracle_v2sw_node.json")
if sw and sm:
    doc.add_heading("Evidence tried (perfect extractor, test)", level=3)
    F = "Stay/switch filter + EEG hazard"
    rows = [("NODE_V2 copy as loaded (used in the loop)", f"{e['test']['auc']:.3f}" if dg else "–",
             pct(sw[F]["decisions"]["acc"]))]
    if v2sw:
        rows.append(("NODE_V2 copy after Stage 1", f"{dg['evidence']['v2sw']['test']['auc']:.3f}" if dg else "–",
                     pct(v2sw[F]["decisions"]["acc"])))
    if lm:
        rows.append(("linear matcher head", f"{lm['test']['auc']:.3f}", "not run (no gain in AUC)"))
    rows.append(("side-aware NODE_V2: ear + matcher, side map learned", f"{lm['test']['node_auc']:.3f}" if lm else "–",
                 pct(sm["Option A: ear + matcher, side map learned"]["decisions"]["acc"])))
    rows.append(("side-aware NODE_V2: side map known (not available with a mono mixture)", "–",
                 pct(sm["Side map known (upper bound of the side information)"]["decisions"]["acc"])))
    if sf:
        rows.append(("side-aware FCTNet-style encoder, side map known", "–",
                     pct(sf["Side map known (upper bound of the side information)"]["decisions"]["acc"])))
    table(["Evidence", "Matcher AUC per 2 s", "Memory accuracy"], rows, [9.6, 3.4, 3.6])
    para("The side-aware encoder's ear signal is the strongest EEG signal found (71 %), but a mono mixture does not say "
         "which voice is on which side, and that side map can only be learned through the weak voice matcher.")

doc.add_heading("6.6 Next steps", level=2)
bullet(" Hold out stimuli while training the matcher, train only a small matching head, and add stimulus-level "
       "augmentation; target: test AUC per 2 s window clearly above 0.55.", "Matcher that generalises to new speech.")
bullet(" Train the hazard on the switch times themselves (sharper peaks, fewer misses), since every missed switch "
       "inverts the later decisions.", "Sharper switch detector.")
bullet(" Binaural mixtures, each ear hearing both talkers with realistic left / right cues, would give the side map "
       "from the audio and let the ear signal (71 %) through. This changes the task, so the numbers would not compare "
       "with the mono results.", "Open decision: binaural input.")

# ------------------------------------------------------------------ 7
doc.add_heading("7. What is new compared with earlier work", level=1)
para("Self-enrollment from the extractor's own past output is not new: the online NeuroHeed model uses an "
     "autoregressive speaker encoder for this [1], and NeuroHeed+ adds an auxiliary attention detector [2]. Bayesian "
     "state-space tracking of attention from M/EEG is also known [3], and SGAD uses a state-guided decision layer on "
     "AASD [5]. What this design adds is a stay/switch semi-Markov filter inside the extractor that decides when to "
     "replace the self-enrolled memory, from the EEG switch hazard and how well the EEG matches the extractor's own "
     "output and remainder, and that sets the output's confidence gate. We did not find this combination in the "
     "papers we checked.")

# ------------------------------------------------------------------ 7
doc.add_heading("References", level=1)
refs = [
    "Z. Pan, M. Borsdorf, S. Cai, T. Schultz and H. Li, “NeuroHeed: Neuro-steered speaker extraction using EEG "
    "signals,” arXiv:2307.14303, 2023.",
    "Z. Pan, G. Wichern, F. G. Germain, S. Khurana and J. Le Roux, “NeuroHeed+: Improving neuro-steered speaker "
    "extraction with joint auditory attention detection,” in Proc. IEEE ICASSP, 2024, pp. 11456–11460.",
    "S. Miran, S. Akram, A. Sheikhattar, J. Z. Simon, T. Zhang and B. Babadi, “Real-time tracking of selective "
    "auditory attention from M/EEG: A Bayesian filtering approach,” Frontiers in Neuroscience, vol. 12, art. 262, 2018.",
    "S.-Z. Yu, “Hidden semi-Markov models,” Artificial Intelligence, vol. 174, no. 2, pp. 215–243, 2010.",
    "Y. Ding, X. Wang, X. Chen, C. Li and F. Chen, “SGAD: A state-guided adaptive decision framework for robust "
    "EEG-based auditory attention switch decoding,” arXiv:2608.01618, 2026.",
    "X. Wang, Y. Ding, Y. Ban, L. Wang and F. Chen, “An open non-invasive EEG dataset for spontaneous auditory "
    "attention switch decoding,” Scientific Data, vol. 13, art. 883, 2026.",
    "J. A. O'Sullivan et al., “Attentional selection in a cocktail party environment can be decoded from single-trial "
    "EEG,” Cerebral Cortex, vol. 25, no. 7, pp. 1697–1706, 2015.",
    "Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel and M. Le, “Flow matching for generative modeling,” in Proc. "
    "ICLR, 2023.",
    "J. Ho and T. Salimans, “Classifier-free diffusion guidance,” arXiv:2207.12598, 2022.",
    "R. Kumar, P. Seetharaman, A. Luebs, I. Kumar and K. Kumar, “High-fidelity audio compression with improved "
    "RVQGAN,” in Proc. NeurIPS, 2023.",
    "J. Silva, J. Kodithuwakku, N. Sirimanna, S. Herath, W. N. Manamperi and J. P. Kulasingham, “NeuroCodec: "
    "EEG-guided latent-domain generative model for high-fidelity target speaker extraction,” arXiv:2610.29815, 2026.",
    "B. Desplanques, J. Thienpondt and K. Demuynck, “ECAPA-TDNN: Emphasized channel attention, propagation and "
    "aggregation in TDNN based speaker verification,” in Proc. Interspeech, 2020.",
    "K. Žmolíková, M. Delcroix, T. Ochiai, K. Kinoshita, J. Černocký and D. Yu, “Neural target speech extraction: "
    "An overview,” IEEE Signal Processing Magazine, vol. 40, no. 3, pp. 8–29, 2023.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.9)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(f"[{i}]\t{r}")
    run.font.size = Pt(10)

with tempfile.TemporaryDirectory() as tmp:                     # Word is only an intermediate: the report is the PDF
    src = pathlib.Path(tmp) / "TSE_switching_module.docx"
    doc.save(src)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", str(src), "--outdir", tmp], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    PDF.write_bytes((pathlib.Path(tmp) / "TSE_switching_module.pdf").read_bytes())
print(f"-> {PDF}")
