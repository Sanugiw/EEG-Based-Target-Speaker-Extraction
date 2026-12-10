"""switch_tse design report -> Docs/TSE_switching_module.pdf (regenerated from the result files as runs finish).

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


# ------------------------------------------------------------------ title
doc.add_paragraph("Switching module inside the TSE block: suggested design", style="Title")
para("EEG-guided target speaker extraction on the AASD dataset · first written 8 December 2026 · updated "
     f"{datetime.datetime.now():%d %B %Y, %H:%M}", italic=True, size=10)

# ------------------------------------------------------------------ 1
doc.add_heading("1. Purpose", level=1)
para("This document suggests how to build the TSE module (block 4 of the system diagram) so that it follows the "
     "listener's attention switches. The switching module sits inside the TSE module. At every step it decides "
     "whether the listener still attends the talker that is being extracted or has moved to the other talker, and it "
     "steers a generative extractor accordingly.")
para("The extractor produces only the attended talker [13]. It never separates both talkers first and then picks one. "
     "The EEG encoder, the audio encoder and the fusion module stay as they are in the system diagram. "
     "Figure 1 on the next page shows the suggested TSE module.")
para("All audio is loudness-normalised first: each talker is scaled to the same active-speech level (−28 dB re "
     "full scale) and the mixture is re-made as their sum. The released files are up to 7 dB unbalanced (the left "
     "talker is louder in 49 of 60 stimuli), and without this step the louder talker steered both the memory and the "
     "matching evidence.")
para("The system uses one EEG encoder, NODE_V2 (block 1). It provides both EEG signals that the switching module "
     "needs: the EEG embedding e(t), which its matcher compares with speech, and the switch hazard h(t) from its slow "
     "branch. No second EEG model is used.")
para("The TSE pipeline keeps its own adapted copy of the NODE_V2 parts it uses (src/switch_tse/eeg.py): the subject "
     "adapter, convolutional front-end, fast recurrent layer, e(t) head, slow recurrent layer and hazard head of the "
     "trained run, plus NODE_V2's speech tower and matcher. The trained NODE_V2 weights are loaded into this copy, "
     "which reproduces NODE_V2's outputs (margins within 1e-4). Only the copy is trained further in Stage 1, and the "
     "weights are saved with the TSE pipeline. The original NODE_V2 code and checkpoints are not changed.")

# ------------------------------------------------------------------ 2
land = doc.add_section(WD_SECTION.NEW_PAGE)
land.orientation = WD_ORIENT.LANDSCAPE
land.page_width, land.page_height = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(land, side, Cm(2.0))
doc.add_heading("2. Block diagram of the TSE module", level=1)
doc.add_picture(str(FIG), width=Cm(25.0))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
para("Figure 1. Suggested TSE module. Grey blocks exist or are already planned in the system diagram. Blue blocks "
     "are the new switching parts. Every path is causal: the module only uses EEG and audio up to the current time.",
     italic=True, size=9.5)
para("The module receives four inputs from the rest of the system. The EEG encoder (NODE_V2) gives the EEG embedding "
     "e(t) and the switch hazard h(t). The fusion module gives the fused features F(t). The audio encoder gives the mixture "
     "encoding M(t). The output is the attended talker ŝ(t), and the past output is fed back into the switching module.")

# ------------------------------------------------------------------ 3
port = doc.add_section(WD_SECTION.NEW_PAGE)
port.orientation = WD_ORIENT.PORTRAIT
port.page_width, port.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(port, side, Cm(2.2))
doc.add_heading("3. How the method works", level=1)

doc.add_heading("3.1 Feedback encoder", level=2)
para("The feedback encoder looks at the last 2 to 4 seconds of the extracted speech ŝ and of the remainder x − ŝ, "
     "where x is the mixture. When the extractor works well, ŝ is the attended talker and x − ŝ is the other talker. "
     "The encoder gives an ECAPA-TDNN speaker embedding [12] for each stream, over the last 3 s: a(t) for the output "
     "and b(t) for the remainder.")

doc.add_heading("3.2 Matching margin", level=2)
para("The matching margin m(t) asks which of the two streams the EEG follows. It uses NODE_V2's own matcher, so the "
     "same encoder gives h(t) and m(t). NODE_V2's speech tower turns the 28-band log-Mel spectrogram of each "
     "(loudness-normalised) stream "
     "into a 64-dimensional embedding at 64 Hz. The matcher compares it with e(t) by Pearson correlation over the last "
     "2 seconds, with learned weights over lags of 0 to 0.5 s. This is the standard speech-tracking idea in attention "
     "decoding [7]:")
formula("m(t) = r(e, speech of ŝ) − r(e, speech of x − ŝ)")
para("A positive margin means that the EEG still follows the extracted talker. A negative margin means that the EEG "
     "follows the other talker better.")

doc.add_heading("3.3 Stay/switch filter", level=2)
para("The filter keeps one number up to date: π(t), the probability that the listener now attends the other talker. "
     "It is a hidden semi-Markov filter [4], like the decision layer already used with SGAD [5]. The difference is "
     "that its two states are “stay” and “switch” instead of “left” and “right”. A mono mixture has no left or right, "
     "so these states fit the input. The filter combines three pieces of information:")
bullet(" In the AASD training labels, attention segments last 9.8 s on average, so a new switch right after a "
       "switch is unlikely. This prior is learned from the training labels.", "How long attention has already stayed (the dwell age).")
bullet(" The slow branch of the EEG encoder already produces it. It says when attention is likely to move, but not "
       "where.", "The EEG hazard h(t).")
bullet(" It says whether the EEG still follows the current talker.", "The matching margin m(t).")
para("The dwell prior and the EEG hazard set the probability that a switch happens at this step:")
formula("logit s(t) = logit h₀(age) + w_h · h(t)")
para("The margin is the evidence: a negative margin makes the “other talker” state more likely. π(t) is updated with "
     "the forward recursion of the semi-Markov model, so it uses only past and present data. The weights w_h, the "
     "evidence model and the dwell prior are all learned.")

doc.add_heading("3.4 Talker memory", level=2)
para("The talker memory c(t) is the speaker embedding that tells the generator whom to extract. While π(t) stays "
     "below 0.5, the memory is refreshed slowly from a(t), so it follows small changes in the extracted voice.")
para("When π(t) passes a threshold θ, and the last commit is older than a refractory time, the module commits a "
     "switch. The memory is replaced by b(t), the embedding of the other talker, and refreshing pauses for 2 s while "
     "the output moves to the new talker. After the commit, π(t) becomes 1 − π(t). The posterior over the dwell age is "
     "kept as it is, because a commit only changes which talker counts as “same”. θ and the refractory time are "
     "chosen on the validation listens.")

doc.add_heading("3.5 Generator and confidence-gated guidance", level=2)
para("The generator is a conditional flow-matching model [8] that works on neural audio codec latents [10], as "
     "NeuroCodec does for EEG-guided extraction [11]. It is conditioned on the mixture encoding M(t), the fused "
     "features F(t) and the talker memory c(t). During training the condition is sometimes dropped, and the target is "
     "then the mixture itself. The model therefore also learns a “null” prediction that simply returns the mixture.")
para("At each sampling step the two predictions are combined with classifier-free guidance [9]:")
formula("v = v_null + w(t) · (v_cond − v_null),    w(t) = max(0, 1 − 2π(t))^γ")
para("w(t) is the confidence that the talker in memory is the attended one. When the filter is confident, w(t) is "
     "close to 1 and the output is the clean target talker. When the filter is unsure (π(t) near 0.5), w(t) is small "
     "and the output moves toward the mixture. This is safer than extracting the wrong talker, because the listener "
     "still hears both voices. γ is tuned on the validation listens.")
para("In the implemented closed loop, the generator samples the conditional estimate s_c (w = 1), and the delivered "
     "output is (1 − w(t)) · x + w(t) · s_c. The feedback encoder and the matching margin always use s_c. If they used "
     "the delivered output, an unsure filter would make the output equal to the mixture, the remainder would be "
     "silent, and the feedback would carry no information.")

doc.add_heading("3.6 Start of a trial", level=2)
para("At the start of a trial there is no output yet, and the first choice should favour neither talker. A probe "
     "extraction of the first 4 s, made with the mixture's speaker embedding, gives one talker (ŝ) and the other "
     "(x − ŝ). The memory then starts as one of the two, chosen at random. In the first run the memory started as the "
     "mixture's embedding, which favoured the louder talker. The switching module corrects a wrong start in the same "
     "way as any other wrong segment. Extraction starts at 4 s, when NODE_V2 gives its first decision.")

doc.add_heading("3.7 Training in two stages", level=2)
para("Training has two stages, each with its own loss. Stage 1 trains the switching part until its loss reaches a "
     "set level; only then does Stage 2 train the extraction.")
bullet(" Trained: the speech tower, matcher, e(t) head and hazard head of the pipeline's copy of NODE_V2 (initialised "
       "from the trained NODE_V2), and the stay/switch filter. The copy's EEG front-end and recurrent layers stay "
       "frozen, and the original NODE_V2 is not touched. The loss is the "
       "switching loss, the log-loss of the filter's posterior P(left talker attended) run through the forward "
       "recursion over 20 s crops of the training listens, plus the matching loss (attended against unattended "
       "talker per 2 s window). Stage 1 stops when the validation switching loss reaches 0.60 (the first run reached "
       "0.670) or stops improving for 8 epochs. The filter's scalars are then refitted on the validation listens, "
       "because on the training listens the margins are more reliable than on new data.",
       "Stage 1, switching.")
bullet(" The EEG side is frozen. The generator (now 12 blocks of width 640, 92.5 M parameters, against 41 M in the "
       "first run) is trained with the flow-matching loss on random 4 s crops of the training stimuli, with a "
       "random target talker. The memory is that talker's speaker embedding from a non-overlapping part of the same "
       "stimulus, with up to 30 % of the other talker's embedding mixed in and a little noise, as an imperfect "
       "extractor would produce it. About 15 % of the steps drop the condition and use the mixture as the target. "
       "Sampling uses 16 Euler steps (8 in the first run). The fused features F(t) are not used, because NODE_V2's "
       "fusion probe found no attention information in them.",
       "Stage 2, extraction.")

# ------------------------------------------------------------------ 4
doc.add_heading("4. Options for each part", level=1)
para("Several parts have more than one reasonable choice. The table lists the options and the suggested choice. The "
     "diagram in Figure 1 shows the suggested choices.")
table(["Part", "Options", "Suggested choice and reason"], [
    ("Generator",
     "A. Conditional flow matching on codec latents.\nB. Mask estimator on M(t), as in the current system diagram.",
     ("A. ", "It is generative, it can hedge toward the mixture through guidance, and NeuroCodec shows that codec "
             "latents work for EEG-guided extraction. B is simpler and useful as a baseline, but it is not generative.")),
    ("Talker embeddings",
     "A. Self-enrollment from the output and the remainder.\nB. Two speaker slots found by clustering speaker "
     "embeddings of the mixture over a long buffer.",
     ("A. ", "It needs only the mixture and EEG at inference and stays causal. Its risk is that errors feed back. B is "
             "more stable, but it needs several seconds of buffered audio for each decision, which adds delay.")),
    ("Switch evidence",
     "A. EEG hazard h(t) only.\nB. Matching margin m(t) only.\nC. Both.",
     ("C. ", "The hazard says when attention moves (AUROC 0.75) but not which talker. The margin says which talker, "
             "but it is weak (55 % at 2 s). Each covers the other's gap.")),
    ("How the decision acts on the generator",
     "A. Hard memory swap plus confidence-gated guidance.\nB. Soft blend: c(t) = (1 − π) · a(t) + π · b(t).",
     ("A. ", "A blended embedding can make the generator produce a voice that is neither talker. With A, uncertainty "
             "moves the output toward the real mixture instead.")),
    ("Speaker encoder",
     "A. Pre-trained ECAPA-TDNN [12], fine-tuned on generator output.\nB. A small encoder trained from scratch with "
     "the rest of the model.",
     ("A. ", "It already separates voices well, and fine-tuning fixes the gap between clean and generated speech. B "
             "has to learn speaker identity from only 60 stimuli.")),
], [3.0, 6.0, 7.6])

# ------------------------------------------------------------------ 5
doc.add_heading("5. Analysis of the current results", level=1)
para("The numbers below come from the NODE_V2 comparison on the test split (144 listens, conv time branch, mean of "
     "three seeds), except the last two rows, which come from earlier SGAD and NODE_V2 runs as stated.")
table(["Measure", "Result", "What it means for the TSE module"], [
    ("EEG–speech matching", "54.9 % (2 s), 57.4 % (4 s), 59.5 % (8 s)",
     "The evidence is weak in each window and grows with time. The filter must collect evidence over several seconds, "
     "and the dwell prior makes this possible."),
    ("Fusion probe (mixture attends to e(t))", "50.6 % with EEG, 50.1 % without EEG, 50.8 % with shuffled EEG",
     "The frame-level fusion does not yet carry which talker is attended. The TSE module cannot rely on F(t) to stay "
     "on the right talker; the talker memory and the switching module have to do that."),
    ("Switch hazard from EEG alone", "AUROC 0.75, also 0.75 with mirrored EEG",
     "The “when” signal is the strongest signal available, and it does not depend on the side. The stay/switch filter "
     "uses it directly."),
    ("Tracker with hard decisions", "Gate 54.7 %, Sw-F1 0.33, latency 1.89 s",
     "Hard decisions at this level are close to chance."),
    ("Hard decisions on clean streams (oracle extractor)", "−0.18 dB SI-SDRi",
     "Even a perfect extractor gains nothing from hard switching at this accuracy. In an earlier simulation with the "
     "SGAD decoder, a hard pick at 64 % accuracy gave −2.2 dB against 0.1 dB for the mixture, and a hard pick only beat "
     "the mixture above about 70 % accuracy. This is why the design falls back toward the mixture when unsure."),
    ("Side-aware encoder (NODE_V2 table F)", "Gate 66.9 %, but 38.4 % on mirrored EEG and 63.1 % without frontal "
     "electrodes",
     "Part of its gain may come from eye or motor signals. A mono mixture has no left or right, so the TSE module "
     "should stay side-blind."),
], [3.6, 4.4, 8.6])
para("The main conclusion is that the weakest link is the EEG evidence about which talker is attended, not the "
     "extractor. The suggested design accepts this. It times switches with the stronger “when” signal, collects the "
     "weak “which” evidence over seconds, and falls back toward the mixture when it is unsure. Improving the matcher "
     "remains the most useful single step, because every part of the switching module depends on m(t).")

doc.add_heading("Risks and how to check them", level=2)
bullet(" If the output becomes a blend of both talkers, a(t) and b(t) look alike and m(t) loses its meaning. Track the "
       "distance between a(t) and b(t), and set w(t) to zero while it is small.", "Errors in the feedback loop.")
bullet(" Listeners pressed a key at each switch [6], so h(t) may partly detect the key press. Check the hazard AUROC "
       "with the central electrodes (C3, Cz, C4) removed and on frames before the key press only.", "Motor confound.")
bullet(" The left talker is louder in 49 of the 60 stimuli. Report attend-left and attend-right results separately; "
       "attend-right is the honest number.", "Loudness bias.")
bullet(" A speaker encoder trained on clean speech may not tell a(t) and b(t) apart on generated speech. Fine-tune it "
       "on generator output and report how often a(t) and b(t) are confused.", "Speaker embeddings of generated speech.")

# ------------------------------------------------------------------ 6
doc.add_heading("6. Results of the first run", level=1)
para("The first run (v1) had no loudness normalisation, started the memory from the mixture's embedding, used the "
     "frozen NODE_V2 matcher and a 41 M-parameter generator with 8 sampling steps. Section 6.5 lists what the second "
     "run changes. The method is implemented in src/switch_tse with NODE_V2 as the only EEG encoder. All results are on the 144 "
     "test listens (8 test stimuli, 18 subjects). SI-SDR is measured at 8 kHz per true attention segment after 4 s "
     "(870 segments), against the attended talker; the mixture scores 0.07 dB. There are 5.1 true switches per trial.")

doc.add_heading("6.1 Switching module with a perfect extractor", level=2)
para("Here the generator is replaced by the clean talker streams, so only the switching decisions are tested. The "
     "output is (1 − w) · mixture + w · memory talker. The filter is fitted on the validation listens.")
table(["Decision layer", "Memory accuracy", "Sw-F1", "Switches / trial", "Hard SI-SDRi", "Gated SI-SDRi"], [
    ("HSMM without EEG hazard (baseline)", "50.1 %", "0.000", "0.0", "+0.29 dB", "−0.01 dB"),
    ("Stay/switch filter with EEG hazard", "51.6 %", "0.110", "0.7", "−0.16 dB", "+0.23 dB"),
    ("NODE_V2's own tracker (hard)", "54.0 %", "0.324", "17.8", "−3.81 dB", "–"),
    ("True labels (upper bound)", "100 %", "0.987", "5.3", "+17.01 dB", "–"),
], [5.0, 2.4, 1.6, 2.4, 2.6, 2.6])
para("The EEG hazard is useful: it lowers the validation log-loss from 0.684 to 0.670, and the filter gives it a "
     "large weight (w_h = 1.78). The matching margin is not: the filter shrinks its weight from 2.4 (the starting "
     "value) to 0.45, so the evidence almost never pushes the memory over the commit threshold.")

doc.add_heading("6.2 Generator with a correct memory", level=2)
para("The generator alone, given the right talker's embedding (test stimuli, 4 s windows every 2 s, both talkers, "
     "464 windows). Guidance w = 0 is the null prediction, w = 1 the conditional one.")
table(["Guidance w", "SI-SDR", "SI-SDRi", "Correct talker"], [
    ("0", "−2.28 dB", "−2.26 dB", "49.8 %"),
    ("0.5", "−0.61 dB", "−0.59 dB", "80.4 %"),
    ("1", "−0.52 dB", "−0.51 dB", "99.6 %"),
    ("1.5", "−4.46 dB", "−4.45 dB", "99.6 %"),
], [3.0, 3.0, 3.0, 3.0])
para("The memory decides the talker almost perfectly (99.6 %), but the audio quality is still low. Training was "
     "still improving when these numbers were taken (validation SI-SDR −1.16 dB at epoch 28, −0.72 dB at epoch 34). "
     "The null prediction is 2.3 dB worse than the real mixture, because of the codec and the sampling. This is why "
     "the closed loop mixes in the real mixture instead of using guidance inside the sampler.")

doc.add_heading("6.3 Closed loop", level=2)
para("Whole test listens are streamed in 1 s blocks, as described in Section 3. The memory, the feedback "
     "embeddings and the NODE_V2 matching margin all come from the generator's own output and remainder.")
table(["Output", "SI-SDR", "SI-SDRi", "Correct talker per segment"], [
    ("Closed loop, hard (w = 1)", "−7.75 dB", "−7.81 dB", "49.1 %"),
    ("Closed loop, confidence-gated", "−0.15 dB", "−0.22 dB", "–"),
    ("True memory from the labels (upper bound of switching)", "−0.88 dB", "−0.95 dB", "96.4 %"),
], [6.4, 2.6, 2.6, 4.0])
para("The memory switched 0.3 times per trial, against 5.1 true switches, so it followed the attended talker only "
     "48.9 % of the time, which is chance. The confidence gate protected the listener: the mean guidance weight was "
     "0.15, so the output stayed close to the mixture (−0.22 dB) instead of extracting the wrong talker for long "
     "stretches (−7.81 dB with hard extraction).")

doc.add_heading("6.4 What the results mean", level=2)
bullet(" The pipeline runs causally on whole trials with one EEG encoder, and the gate keeps the output safe when the "
       "evidence is weak.", "The design works end to end.")
bullet(" NODE_V2's “which talker” evidence is too weak for the filter to act on (matching about 55 % on 2 s "
       "windows). As a reference only, outside the system, a stronger matcher (FCTNet from SGAD, which would be a "
       "second encoder) gave the same filter 61.8 % memory accuracy and +1.27 dB gated SI-SDRi with clean streams. "
       "The module therefore gains as soon as the matcher improves, and improving NODE_V2's matcher is the main next "
       "step.", "The matcher is the main limit.")
bullet(" Even with perfect switching the generator gives −0.95 dB. More training, more sampling steps and a "
       "stronger generator are the second next step.", "The generator is the second limit.")

doc.add_heading("6.5 Second run (v2)", level=2)
para("The analysis of the first run led to five changes, all in place for the second run:")
bullet(" Both talkers at the same level, so loudness cannot steer the memory or the evidence.", "Loudness normalisation.")
bullet(" The memory starts as a randomly chosen one of the two talkers (Section 3.6). In the first run it started on "
       "the louder left talker and stayed there: 72 % of attend-left and 73 % of attend-right segments were "
       "extracted as the left talker.", "Neutral start.")
bullet(" The matcher of the pipeline's copy of NODE_V2 is trained with the switching loss before the generator "
       "(Section 3.7). A run with the copy before Stage 1 is kept as the comparison. Its evidence was "
       "the main limit: on clean test streams it separated the two attention states by only d′ = 0.18 per 2 s "
       "window.", "Two-stage training.")
bullet(" 92.5 M instead of 41 M parameters, 16 instead of 8 sampling steps, and a comparison of 8, 16 and 32 steps. "
       "With a correct memory, the first-run generator reached +1.6 dB SI-SDR on the easiest targets, against a "
       "codec ceiling of +6.8 dB (DAC encode and decode of the clean talkers), so about 7 dB is lost in generation.",
       "Larger generator.")
bullet(" STOI and narrow-band PESQ are reported next to SI-SDR, because SI-SDR undervalues codec-based generation: "
       "even the codec alone reaches only 6.8 dB.", "More metrics.")
para("A refine step follows the second run. In the second run's generator the other talker is already 18 dB down "
     "(signal-to-interference ratio), but artifacts limit SI-SDR to about 1 dB (signal-to-artifact ratio +1.2 dB): "
     "the generator re-synthesises the waveform, so its fine structure and phase do not match the reference.")
bullet(" The generator is fine-tuned with an extra loss on the decoded waveform (multi-resolution Mel distance and "
       "SI-SDR), computed through the frozen DAC decoder on the one-step estimate of the flow.", "Waveform loss.")
bullet(" 8, 16 or 32 Euler steps, chosen on the validation stimuli.", "Sampling steps.")
bullet(" A time-frequency mask built from the output and the remainder is applied to the mixture, so the output keeps "
       "the mixture's own phase. It refines the one extracted talker; no second talker is extracted or gated. On one "
       "validation stimulus it raised SI-SDR from +2.2 to +6.4 dB, STOI from 0.68 to 0.74 and PESQ from 1.81 to 2.14 "
       "with a correct memory.", "Mask post-filter.")
para("The second run and the refine step run one after the other. Their results appear in Sections 6.6 and 6.7 as "
     "each part finishes; this document is regenerated from the result files.")


# ------------------------------------------------------------------ 6.6 / 6.7: filled from the result files
def pct(x):
    return f"{100 * x:.1f} %"


def db(x):
    return f"{x:+.2f} dB"


def pending(what):
    para(f"Pending: {what}.", italic=True)


doc.add_heading("6.6 Results of the second run", level=2)
hist = jload(K2 / "history.json")
if hist:
    ev = [r for r in hist if "si_sdr" in r]
    b = max(ev, key=lambda r: r["si_sdr"])
    n_ep = f"{hist[-1]['epoch']} epochs" + ("" if hist[-1]["epoch"] >= 150 else " so far")
    para(f"Generator training: {n_ep}; best validation SI-SDR {db(b['si_sdr'])} "
         f"({db(b['si_sdri'])} over the mixture, STOI {b.get('stoi', float('nan')):.3f}, correct talker {pct(b['acc'])}) "
         f"at epoch {b['epoch']}. Stage 1 stopped at epoch 3 of switching training (validation switching loss 0.830): "
         "after that its validation loss rose while the training loss kept falling, i.e. it overfitted to the 44 "
         "training stimuli, and the evidence's validation d′ fell from 0.237 (the NODE_V2 copy as loaded) to 0.163.")
doc.add_heading("Switching with a perfect extractor (test, normalised audio)", level=3)
rows = []
for run, name in (("node_pretrained", "NODE_V2 copy as loaded"), ("v2sw", "after Stage 1")):
    r = jload(R2 / f"switch_oracle_{run}_node.json")
    if r and "Stay/switch filter + EEG hazard" in r:
        f, d = r["Stay/switch filter + EEG hazard"], r["Stay/switch filter + EEG hazard"]["decisions"]
        v = f.get("val_nll")
        rows.append((f"stay/switch filter, evidence: {name}", pct(d["acc"]), pct(d["acc_right"]), f"{d['sw_f1']:.3f}",
                     f"{d['switches_per_trial']:.1f}", db(f["oracle_hard"]["si_sdri"]), db(f["oracle_gated"]["si_sdri"]),
                     "–" if v is None else f"{v:.3f}"))
        lab = r.get("Oracle labels")
if rows:
    rows.append(("true labels (upper bound)", "100 %", "100 %", f"{lab['decisions']['sw_f1']:.3f}",
                 f"{lab['decisions']['switches_per_trial']:.1f}", db(lab["oracle_hard"]["si_sdri"]), "–", "–"))
    table(["Decision layer", "Accuracy", "Right", "Sw-F1", "Sw / trial", "Hard", "Gated", "Val NLL"], rows,
          [4.6, 1.8, 1.6, 1.4, 1.6, 1.9, 1.9, 1.5])
    para("Accuracy: memory = attended talker (balanced); Right: attend-right only; Sw / trial: switches per trial; "
         "Hard / Gated: SI-SDRi of the hard and confidence-gated outputs; Val NLL: validation log-loss of the filter.",
         italic=True, size=9)
    para("The closed loop uses the evidence whose refitted filter has the lower validation NLL.")
else:
    pending("the switching results of the second run")

doc.add_heading("Generator with a correct memory (test)", level=3)
tc = jload(R2 / "test_clean.json")
if tc:
    mx = next(iter(tc.values()))["mixture"]
    para(f"Mixture: SI-SDR {db(mx['si_sdr'])}, STOI {mx['stoi']:.3f}, PESQ {mx['pesq']:.2f}. Post-filter 1 / 2: the "
         "mask power. Accuracy = the output is closer to the target than to the other talker.")
    table(["Guidance w", "Euler steps", "Post-filter", "SI-SDR", "SI-SDRi", "STOI", "PESQ", "Accuracy"],
          [tuple(k.split(", ")[i].split("=")[1] for i in range(3)) + (db(v["si_sdr"]), db(v["si_sdri"]),
                                                                       f"{v['stoi']:.3f}", f"{v['pesq']:.2f}", pct(v["acc"]))
           for k, v in tc.items()], [1.8, 1.8, 1.8, 2.2, 2.2, 1.6, 1.6, 2.0])
else:
    pending("the clean-memory test of the second run")


def loop_section(res, title):
    doc.add_heading(title, level=3)
    if not res:
        pending(title.lower())
        return
    names = [("hard", "hard (w = 1)"), ("gated", "confidence-gated"), ("hard_pf", "hard + post-filter"),
             ("gated_pf", "gated + post-filter"), ("oracle", "true memory (upper bound)"),
             ("oracle_pf", "true memory + post-filter")]
    mx, d = res["mixture"], res["decisions"]
    para(f"Evidence: {res.get('evidence_run', '?')}; start: {res.get('start', '?')}; {res.get('steps', '?')} Euler "
         f"steps; post-filter power {res.get('pf_power', '?')}; generator {res.get('generator', 'best.pt')}. "
         f"{res['n']} attention segments; mixture SI-SDR {db(mx['si_sdr'])}, STOI {mx['stoi']:.3f}, PESQ {mx['pesq']:.2f}.")
    table(["Output", "SI-SDR", "SI-SDRi", "STOI", "PESQ", "Correct talker"],
          [(n, db(res[k]["si_sdr"]), db(res[k]["si_sdri"]), f"{res[k]['stoi']:.3f}", f"{res[k]['pesq']:.2f}",
            pct(res[k]["acc"]) if "acc" in res[k] else "–") for k, n in names if k in res],
          [5.0, 2.2, 2.2, 1.8, 1.8, 2.6])
    para(f"Memory: accuracy {pct(d['acc'])} (attend-left {pct(d['acc_left'])}, attend-right {pct(d['acc_right'])}); "
         f"{d['switches_per_trial']:.1f} switches per trial against {d['true_per_trial']:.1f} true; Sw-F1 "
         f"{d['sw_f1']:.3f}; mean guidance weight {res.get('mean_w', float('nan')):.2f}.")


loop_section(jload(R2 / "test_loop.json"), "Closed loop (test)")

if jload(R2 / "test_loop.json") and tc:
    doc.add_heading("What the second run shows", level=3)
    bullet(" With a correct memory the larger generator extracts the right talker in every window. Without the memory "
           "(w = 0) it picks a talker at random (50 %), so the memory, not loudness, decides which talker comes out. "
           "8 Euler steps are better than 16 and 32 (+2.05 against +1.61 and +1.33 dB SI-SDRi). The mask post-filter "
           "adds about 4.6 dB: +6.68 dB SI-SDRi, STOI 0.783 (mixture 0.658) and PESQ 2.33 (mixture 1.75) with 8 steps "
           "and mask power 1. Guidance above 1 overshoots (w = 1.5: −2.71 dB without the post-filter).",
           "The extraction part now works.")
    bullet(" The refitted filter's validation log-loss is 0.670 with the NODE_V2 copy as loaded and 0.676 after "
           "Stage 1, against 0.693 for a coin flip. With a perfect extractor the memory is right 50.7 % and 51.5 % of "
           "the time: the filter learns that the evidence is unreliable and rarely switches (0.4 to 0.5 switches per "
           "trial against 5.1 true). Following the sign of the 2 s matching margin directly is right only 53 to 54 % "
           "of the time and makes about 28 false switches per trial. Stage 1 did not help: it overfitted the 44 "
           "training stimuli.", "The EEG evidence is at chance on new stimuli.")
    bullet(" With the memory at chance (48.8 %), hard extraction gives the wrong talker in half of the segments, which "
           "costs −9.47 dB. The confidence gate sees that the evidence is weak, keeps the mean guidance weight at 0.13 "
           "and returns almost the mixture (−0.12 dB): safe, but no gain. With the true memory the same causal loop "
           "gives +0.59 dB, and +3.99 dB with the post-filter. The gap to the clean-memory test with the same settings "
           "(16 steps, mask power 2: +5.71 dB) is the cost of running on whole trials with switches and a memory "
           "enrolled from the system's own output. This loop used 16 steps and mask power 2; the refined loop uses the "
           "steps and mask power chosen on validation.",
           "The closed loop is limited by the evidence, not the generator.")
    bullet(" The next gain has to come from the matching evidence of the single NODE_V2 encoder. Options: (a) longer "
           "matching windows (4 to 8 s) with the stay/switch filter absorbing the extra delay; (b) a lighter Stage 1 "
           "(fewer trainable layers, stronger augmentation), since it overfits the 44 training stimuli; "
           "(c) subject-specific calibration of the matcher on a few labelled trials.",
           "Next step.")

doc.add_heading("6.7 Refine step", level=2)
rh = jload(K2 / "refine_history.json")
if rh:
    ev = [r for r in rh if "si_sdr" in r]
    b = max(ev, key=lambda r: r["si_sdr"])
    para(f"Waveform-loss fine-tuning: {rh[-1]['epoch']} epochs; validation SI-SDR {db(ev[0]['si_sdr'])} at the start "
         f"(the second run's generator) and {db(b['si_sdr'])} at its best (epoch {b['epoch']}, STOI "
         f"{b.get('stoi', float('nan')):.3f}).")
else:
    pending("the waveform-loss fine-tuning (it starts after the second run)")
vc = jload(R2 / "val_clean_refine_best.json")
if vc:
    best = max(((v["si_sdr"], k) for k, v in vc.items() if k.startswith("w=1,")))[1]
    para(f"Chosen on the validation stimuli at w = 1: {best.split(', ')[1].replace('steps=', '')} Euler steps, "
         f"post-filter {best.split(', ')[2].replace('pf=', '')} (validation SI-SDR {db(vc[best]['si_sdr'])}).")
tcr = jload(R2 / "test_clean_refine_best.json")
doc.add_heading("Refined generator with a correct memory (test)", level=3)
if tcr:
    table(["Guidance w", "Euler steps", "Post-filter", "SI-SDR", "SI-SDRi", "STOI", "PESQ", "Accuracy"],
          [tuple(k.split(", ")[i].split("=")[1] for i in range(3)) + (db(v["si_sdr"]), db(v["si_sdri"]),
                                                                       f"{v['stoi']:.3f}", f"{v['pesq']:.2f}", pct(v["acc"]))
           for k, v in tcr.items()], [1.8, 1.8, 1.8, 2.2, 2.2, 1.6, 1.6, 2.0])
    para("The waveform loss helps the raw output most: at w = 1 and 8 steps, SI-SDRi rises from +2.05 to +3.14 dB and "
         "STOI from 0.731 to 0.746. With the post-filter the gain is smaller, +6.68 to +7.05 dB, STOI 0.783 to 0.793 and "
         "PESQ 2.33 to 2.39, because the post-filter already removes most of the phase and fine-structure errors that "
         "the waveform loss targets. The right talker is still extracted in every window, and too much guidance "
         "(w = 1.5) hurts less than before (−0.13 against −2.71 dB without the post-filter). The extraction part is "
         "therefore close to what this codec allows; further gains for the whole system must come from the switching "
         "evidence (Section 6.8).")
else:
    pending("the refined generator's clean-memory test")
loop_section(jload(R2 / "test_loop_refine_best.json"), "Closed loop with the refined generator (test)")
if jload(R2 / "test_loop_refine_best.json"):
    para("With the true memory the refined generator gains +5.15 dB in the causal loop (before refine +3.99 dB), with "
         "STOI 0.771 and PESQ 2.18 against 0.669 and 1.76 for the mixture. This loop used 8 steps and mask power 1, as "
         "chosen on validation; the earlier loop used 16 steps and mask power 2. The switching module is unchanged, so "
         "the memory is still at chance (48.9 %): hard extraction gives −4.04 dB with the post-filter (before refine "
         "−6.86 dB), and the gated output stays at the mixture. Because a right segment now gains more, the memory "
         "accuracy needed for hard extraction to beat the mixture falls from 78 % to 69 % (Section 6.8).")

# ------------------------------------------------------------------ 6.8: diagnosis (diagnose.py)
dg = jload(R2 / "diagnosis.json")
doc.add_heading("6.8 Why the closed loop stays at chance", level=2)
if dg:
    e = dg["evidence"]["node_pretrained"]
    i10, i20 = e["integration"]["10s"]["test"], e["integration"]["20s"]["test"]
    pt, ph = e["parity_true"]["test"], e["parity_hazard"]
    para("diagnose.py looks at the switching evidence on its own, without the generator. The numbers are for the "
         "evidence used in the closed loop (the NODE_V2 copy as loaded) on the test listens.", italic=True)
    table(["Evidence", "Train AUC", "Val AUC", "Test AUC", "Test accuracy", "Test d′"],
          [(run, f"{r['train']['auc']:.3f}", f"{r['val']['auc']:.3f}", f"{r['test']['auc']:.3f}", pct(r["test"]["acc"]),
            f"{r['test']['dprime']:.3f}") for run, r in dg["evidence"].items()], [4.0, 2.2, 2.2, 2.2, 2.6, 2.0])
    bullet(f" Per 2 s window the matching margin reaches AUC {e['train']['auc']:.2f} on the training stimuli but only "
           f"{e['test']['auc']:.2f} on the test stimuli. NODE_V2 was trained on the same 44 training stimuli, so most of "
           "what it learned about “which talker” is tied to those stimuli and does not transfer to new speech. Every "
           f"subject is weak (test AUC {min(e['subjects'].values()):.2f} to {max(e['subjects'].values()):.2f}), so this "
           "is not a few bad subjects.", "The matcher does not generalise to new stimuli.")
    bullet(f" Averaged over longer spans of one attention state the margin gets better as expected for independent "
           f"weak windows: AUC {i10['auc']:.2f} ({pct(i10['acc'])}) over 10 s and {i20['auc']:.2f} ({pct(i20['acc'])}) "
           "over 20 s. But attention segments last about 10 s on average (median 9 s), so within one segment there is never enough "
           "evidence for a confident decision.", "The evidence is real but slow.")
    bullet(" Attention changes side at 97 % of the markers (5500 of 5677 consecutive segments). So the attended talker "
           "is fixed by the side at the start and the number of switches since then. If the switch times are known, "
           "the margin can be summed over the whole trial with its sign flipped at every switch. With the true switch "
           f"times this gives {pct(pt['acc'])} accuracy, rising from {pct(pt['by_time'][0])} in the first 10 s to "
           f"{pct(pt['by_time'][-1])} at the end of the trial; the start side is right in "
           f"{pct(e['parity_true']['whole_trial_test'])} of listens. This is the most the current matcher can give.",
           "Switch timing is the second loss.")
    bullet(f" NODE_V2's hazard does rise after true switches (AUC {e['hazard_auc']:.2f} for the 1.5 s after a switch), "
           f"but as a switch detector it finds {ph['switches_per_trial']:.1f} switches per trial against 5.1 true. "
           "Every missed or false switch inverts all later decisions, so with detected switches the same accumulation "
           f"gives only {pct(ph['acc'])}, and it falls towards 50 % by the end of the trial. The stay/switch filter is "
           "the Bayesian version of the same idea, and it ends up at the same place (about 51 %).",
           "The hazard is informative but not precise enough.")
    lp = dg["loop"].get("test_loop_refine_best.json") or dg["loop"].get("test_loop.json")
    if lp:
        bullet(f" A wrong-talker segment costs {lp['hard_pf']['wrong']:+.1f} dB and a right one gains "
               f"{lp['hard_pf']['right']:+.1f} dB (hard extraction with the post-filter), so the memory has to be right "
               f"in at least {pct(lp['hard_pf']['break_even'])} of segments before hard extraction beats the mixture "
               f"({pct(lp['hard']['break_even'])} without the post-filter). The gate cannot tell right from wrong "
               f"segments either: its mean weight is {lp['w_when_right']:.2f} when right and {lp['w_when_wrong']:.2f} "
               "when wrong. It only protects the output by staying low everywhere.",
               "Hard extraction needs a high accuracy.")
        bd = lp["by_duration"]
        bullet(f" With the true memory, segments shorter than 4 s gain {db(bd[0]['oracle_pf'])} and segments of 12 to "
               f"20 s {db(bd[3]['oracle_pf'])} (with the post-filter). The first seconds after a switch are lost to the "
               "2 s pause and to refreshing the memory from the new output.", "Short segments lose most.")
    doc.add_heading("What to change next", level=3)
    para("All options keep one EEG encoder (the pipeline's copy of NODE_V2) and the generator as it is. They are ordered "
         "by expected gain.")
    bullet(" Train the matcher so that it generalises across stimuli: hold out stimuli during NODE_V2-copy training "
           "(the current copy has seen all 44 training stimuli), freeze the speech side and train only a small matching "
           "head, and add stimulus-level augmentation. Target: test AUC per 2 s window well above 0.55.",
           "Option A, matcher generalisation (largest gain).")
    bullet(" Train the hazard as a switch detector (sharper peaks, fewer misses), for example with a loss on the "
           "switch times themselves. The filter already carries the evidence across switches, but every uncertain "
           "switch mixes its two hypotheses and throws most of the accumulated evidence away. With exact switch times "
           f"the current matcher would reach {pct(pt['acc'])}; with the current hazard it reaches {pct(ph['acc'])}. "
           "Detection precision matters more than the hazard's AUC.", "Option B, a sharper switch detector.")
    bullet(" Shorten the 2 s memory pause and refresh the memory faster after a commit; this targets the short "
           "segments.", "Option C, faster memory hand-over.")
else:
    pending("the diagnosis (diagnose.py)")


# ------------------------------------------------------------------ 6.9: side-aware encoder, side map learned (sidemap.py)
def sidemap_rows(r):
    names = (("Option A: ear + matcher, side map learned", "side map learned from the EEG"),
             ("Side map known (upper bound of the side information)", "side map known (upper bound)"),
             ("Ear head only, side map known", "ear head only, side map known"),
             ("Matcher only (convside margin, side-blind use)", "voice matcher only"))
    out = []
    for key, name in names:
        if key in r:
            d, h = r[key]["decisions"], r[key].get("posterior_acc_by_half", {})
            out.append((name, pct(d["acc"]), pct(d["acc_right"]), pct(h["first_half"]) if h else "–",
                        pct(h["second_half"]) if h else "–", f"{d['sw_f1']:.3f}", f"{d['switches_per_trial']:.1f}",
                        db(r[key]["oracle_hard"]["si_sdri"]), db(r[key]["oracle_gated"]["si_sdri"])))
    return out


sm = jload(R2 / "sidemap_oracle.json")
doc.add_heading("6.9 Side-aware encoder with a side map learned from the EEG (mono mixture)", level=2)
para("Discussed as “Option A” (not the options of Section 6.8). The side-aware NODE_V2 run (convside, NODE_V2 table F) "
     "adds an attended-ear head that reads the signed left − right band power: it says “left” or “right” far better "
     "than the matcher says “voice A” or “voice B”. A mono mixture does not say which voice was on which side, so the "
     "filter tracks a second hidden variable, the side map (“voice A is on the left” or “on the right”). The map is "
     "fixed within a trial and starts at 50/50; it is learned from the EEG, because the voice attended is A when (ear "
     "left, A on the left) or (ear right, A on the right). The ear may switch (semi-Markov dwell prior + EEG hazard); "
     "the map never does. The rest of the module is unchanged: one generator pass on the memory, the memory swaps on "
     "P(other) > θ, confidence-gated output (1 − w)·mixture + w·ŝ. Weights fitted on the validation listens "
     "(sidemap.py); one EEG encoder (convside gives e(t), the ear logit and the hazard).")
if sm:
    doc.add_heading("Switching with a perfect extractor (test, normalised audio)", level=3)
    table(["Decision layer", "Accuracy", "Right", "0–30 s", "30–60 s", "Sw-F1", "Sw / trial", "Hard", "Gated"],
          sidemap_rows(sm) + [("true labels", "100 %", "100 %", "–", "–",
                               f"{sm['Oracle labels']['decisions']['sw_f1']:.3f}",
                               f"{sm['Oracle labels']['decisions']['switches_per_trial']:.1f}",
                               db(sm["Oracle labels"]["oracle_hard"]["si_sdri"]), "–")],
          [3.4, 1.9, 1.7, 1.6, 1.6, 1.5, 1.4, 1.9, 1.9])
    para("0–30 s / 30–60 s: accuracy of the posterior P(attend A) > 0.5 in each half of the trial. Hard / Gated: "
         "SI-SDRi of (1 − w)·mixture + w·memory talker with clean talkers.", italic=True, size=9)
    mp = sm["Option A: ear + matcher, side map learned"].get("map")
    if mp:
        doc.add_heading("How the side map develops over a trial (test)", level=3)
        table(["Time", "Mean P(map correct)", "Map correct (P > 0.5)", "Confident, correct (P > 0.9)",
               "Confident, wrong (P < 0.1)"],
              [(k, f"{v['mean_p_correct']:.2f}", pct(v["correct"]), pct(v["locked_correct"]), pct(v["locked_wrong"]))
               for k, v in mp.items()], [2.0, 3.4, 3.6, 3.8, 3.8])
    known = sm["Ear head only, side map known"]
    learned = sm["Option A: ear + matcher, side map learned"]
    bullet(f" With the side map known, the ear head alone gives {pct(known['decisions']['acc'])} memory accuracy and "
           f"{db(known['oracle_hard']['si_sdri'])} with a perfect extractor, against about 51 % and +0.25 dB for every "
           "side-blind evidence so far. The side information is the strongest EEG signal found for this module.",
           "The side carries the information.")
    bullet(f" Learned from the EEG, the map leans the right way in about 60 % of trials but is confident in only "
           f"{pct(mp['58s']['locked_correct']) if mp else '–'} by the end of the minute, so the gate keeps the output at "
           f"the mixture ({pct(learned['decisions']['acc'])}, {db(learned['oracle_gated']['si_sdri'])} gated). The map "
           "can only be learned through the voice matcher, which is near chance (53.5 % per 2 s window on the "
           "normalised test streams; the ear head: 70 % per 0.25 s).", "The map does not lock.")
    bullet(" A stronger voice matcher pays twice: directly, and by letting the strong ear signal through the side "
           "map. A side-aware FCTNet-style encoder (src/fctside) is being trained to test this: the same losses as "
           "convside, but loudness-normalised speech and random stream swaps, so its matcher cannot learn the side "
           "from order or loudness.", "Next: a stronger matcher.")
    ft = jload(ROOT / "results" / "fctside" / "test_metrics.json")
    sf = jload(R2 / "sidemap_fctside_oracle.json")
    doc.add_heading("Side-aware FCTNet-style encoder (src/fctside)", level=3)
    if ft:
        b = lambda d: pct(d["balanced"])
        table(["Encoder (test)", "Voice matcher, 2 s", "Ear head, 0.25 s", "Ear head, 2 s mean"],
              [(n, b(ft[k]["match"]), b(ft[k]["ear"]), b(ft[k]["ear_2s"])) for k, n in
               (("fctside", "fctside"), ("fctside_mirrored", "fctside, mirrored EEG"), ("convside", "NODE_V2 convside"))
               if k in ft], [5.0, 3.8, 3.8, 3.8])
        para("Mirrored EEG: the matcher must not drop (a drop means it uses the side); the ear head should flip.",
             italic=True, size=9)
    if sf:
        table(["Decision layer (fctside evidence)", "Accuracy", "Right", "0–30 s", "30–60 s", "Sw-F1", "Sw / trial",
               "Hard", "Gated"], sidemap_rows(sf), [3.4, 1.9, 1.7, 1.6, 1.6, 1.5, 1.4, 1.9, 1.9])
    if not (ft and sf):
        pending("the fctside encoder's training and its perfect-extractor test")
else:
    pending("the side-map test (sidemap.py)")


doc.add_heading("7. What is new compared with earlier work", level=1)
para("Self-enrollment from the extractor's own past output is not new: the online NeuroHeed model uses an "
     "autoregressive speaker encoder for this [1]. NeuroHeed+ adds an auxiliary attention detector to reduce speaker "
     "confusion [2]. Bayesian state-space tracking of attention from M/EEG is also known [3], and SGAD uses a "
     "state-guided decision layer on AASD [5].")
para("What this design adds is a stay/switch semi-Markov filter inside the extractor. It decides when to replace the "
     "self-enrolled talker memory, using the EEG switch hazard together with how well the EEG matches the extractor's "
     "own output and remainder. It also sets the strength of the generative guidance from its own confidence. We did "
     "not find this combination in the papers we checked.")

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
