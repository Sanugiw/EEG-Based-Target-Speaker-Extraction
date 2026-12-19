"""switch_tse weekly update: 4 slides (block diagram, design choices, results, why switching fails + next).

    ~/.venvs/docs/bin/python report/make_slides.py   # -> Docs/switch_tse_weekly_update.pptx (numbers typed in)
"""
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

OUT = "/home/sanugi/projects/AASD_Transformer/Docs/switch_tse_weekly_update.pptx"
HEAD, BODY = "Cambria", "Calibri"
INK, TEAL, CORAL, GREEN = "1B2A30", "0B4F5C", "D9573B", "2E8B57"
SOFT, CORAL_T, TEAL_T, GREY_T = "7FA9B0", "F6DDD5", "DCEBEE", "EEF4F5"
rgb = lambda h: RGBColor.from_string(h)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
LAYOUT = prs.slide_layouts[5]                                    # title only


def new_slide(title, notes):
    s = prs.slides.add_slide(LAYOUT)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.5), Inches(0.3), Inches(12.33), Inches(0.8)
    tf = t.text_frame
    tf.text = title
    tf.margin_left = tf.margin_right = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.runs[0]
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(30), True, HEAD, rgb(TEAL)
    text(s, "switch_tse · weekly update · 2026-12-11", 0.5, 7.0, 6, 0.3, size=10, color=SOFT)
    text(s, str(len(prs.slides)), 12.3, 7.0, 0.5, 0.3, size=10, color=SOFT, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def text(s, runs, x, y, w, h, size=12, color=INK, bold=False, italic=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=BODY, name=None):
    """runs: str, or list of paragraphs; each paragraph a list of (text, dict) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [[(runs, {})]] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        for t, o in para:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def box(s, name, x, y, w, h, title, sub, kind):
    fill, line = {"sw": (CORAL_T, CORAL), "io": (GREY_T, SOFT), "audio": (TEAL_T, TEAL)}[kind]
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = name
    sh.adjustments[0] = 0.12
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    sh.line.color.rgb = rgb(line); sh.line.width = Pt(1.5)
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.04))
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = title
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(14), True, BODY, rgb(INK)
    if sub:
        p = tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = sub
        r.font.size, r.font.name, r.font.color.rgb = Pt(11), BODY, rgb(INK)


def line(s, x1, y1, x2, y2, color=INK, dash=False, head=True):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(1.5)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if head:
        ln = c.line._get_or_add_ln()
        ln.append(etree.SubElement(ln, qn("a:tailEnd"), type="triangle", w="med", len="med"))
    return c


def label(s, t, x, y, w, h, color=INK, size=11, italic=False, align=PP_ALIGN.CENTER):
    text(s, t, x, y, w, h, size=size, color=color, italic=italic, align=align, anchor=MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------- slide 1: block diagram
s = new_slide("Version 2: switching inside the extractor",
    "Two rows. Top: the EEG side. One encoder (our NODE_V2 copy) gives a switch hazard and a match score. The match "
    "score compares the EEG with the extractor's own output s-hat and the remainder x minus s-hat. A stay/switch "
    "filter combines them with how long the current stretch has lasted and decides every 0.25 s whether to keep or "
    "replace the talker memory. Bottom: the audio side. The mixture goes through the DAC encoder; a flow-matching "
    "generator extracts the talker in the memory; DAC decodes; a learned refiner cleans up; the gate blends the refined "
    "output with the mixture, leaning on the mixture when the filter is unsure. The memory is refilled from the generator's output (feedback).")
TOP, BOT, H = 1.55, 4.7, 0.95
box(s, "EEG", 0.5, TOP, 1.1, H, "EEG", "62 channels", "io")
box(s, "NODE_V2 encoder", 1.9, TOP, 2.3, H, "NODE_V2 EEG encoder", "one encoder", "sw")
box(s, "Stay/switch filter", 6.0, TOP, 2.6, H, "Stay / switch filter", "semi-Markov, every 0.25 s", "sw")
line(s, 1.6, TOP + H / 2, 1.9, TOP + H / 2)
line(s, 4.2, TOP + 0.3, 6.0, TOP + 0.3, CORAL)
label(s, "switch hazard h(t)", 4.2, TOP - 0.05, 1.8, 0.3, CORAL)
line(s, 4.2, TOP + 0.68, 6.0, TOP + 0.68, CORAL)
text(s, [[("match m(t)", {})], [("EEG vs ŝ and x − ŝ", {"size": 10})]], 4.2, TOP + 0.74, 1.8, 0.45, size=11, color=CORAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
box(s, "Talker memory", 3.4, 3.2, 5.8, 0.75, "Talker memory c(t): DAC latents of 3 s",
    "stay: last 3 s of ŝ · after a switch: last 3 s of x − ŝ", "sw")
line(s, 7.3, TOP + H, 7.3, 3.2, CORAL)
label(s, "keep / replace", 7.4, 2.62, 1.4, 0.35, CORAL, align=PP_ALIGN.LEFT)
box(s, "Mixture", 0.5, BOT, 1.1, H, "Mixture", "x, mono", "io")
box(s, "DAC encoder", 1.9, BOT, 1.2, H, "DAC", "encoder", "audio")
box(s, "Generator", 3.4, BOT, 2.2, H, "Flow-matching generator", "8 steps", "audio")
box(s, "DAC decoder", 5.9, BOT, 1.2, H, "DAC", "decoder", "audio")
box(s, "Refiner", 7.4, BOT, 1.8, H, "Learned refiner", "T-F mask, −SI-SDR", "audio")
box(s, "Gate", 9.5, BOT, 1.6, H, "Confidence gate", "(1 − w)·x + w·refined", "sw")
box(s, "Output", 11.4, BOT, 1.4, H, "Attended talker", None, "io")
mid = BOT + H / 2
for a, b in ((1.6, 1.9), (3.1, 3.4), (5.6, 5.9), (7.1, 7.4), (9.2, 9.5), (11.1, 11.4)):
    line(s, a, mid, b, mid)
line(s, 4.5, 3.95, 4.5, BOT, CORAL)
line(s, 8.3, 3.95, 8.3, BOT, CORAL)
line(s, 6.5, BOT, 6.5, 3.95, INK, dash=True)
label(s, "feedback ŝ", 5.6, 4.15, 0.85, 0.35, INK, size=10, italic=True, align=PP_ALIGN.RIGHT)
line(s, 8.6, TOP + H / 2, 10.3, TOP + H / 2, CORAL, head=False)
line(s, 10.3, TOP + H / 2, 10.3, BOT, CORAL)
label(s, "P(other) sets the gate weight w", 8.75, TOP + 0.08, 3.6, 0.35, CORAL, align=PP_ALIGN.LEFT)
for x, fill, ln, t, w in ((0.5, CORAL_T, CORAL, "switching (EEG side, new)", 2.6),
                         (3.7, TEAL_T, TEAL, "extraction (audio side)", 2.4)):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(6.1), Inches(0.35), Inches(0.25))
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill); sh.line.color.rgb = rgb(ln); sh.shadow.inherit = False
    label(s, t, x + 0.45, 6.1, w, 0.25, INK, size=12, align=PP_ALIGN.LEFT)
label(s, "Only the attended talker is generated; nothing is separated and then picked.", 6.7, 6.05, 6.1, 0.35,
      TEAL, size=12, italic=True, align=PP_ALIGN.LEFT)

# ---------------------------------------------------------------- slide 2: design choices
s = new_slide("Design choices and where they come from",
    "Each row: what we built, why, and which paper the idea comes from. The new part is the combination: a stay/switch "
    "filter inside the extractor that decides when to replace the self-enrolled memory and sets the confidence gate. "
    "We did not find this combination in the papers we checked.")
rows = [
    ("EEG evidence", "One encoder (NODE_V2) gives a switch hazard and a match score",
     "Team rule: one EEG encoder; causal and already trained on AASD", "O'Sullivan 2015 (envelope matching); NODE_V2 (ours)"),
    ("Switch decision", "Stay / switch semi-Markov filter: dwell-time prior + EEG; switch when P > 0.7",
     "Stretches last ~10 s; a filter adds up weak evidence over time", "Miran 2018 (Bayesian tracking); Yu 2010 (HSMM); SGAD 2026"),
    ("Talker memory", "Last 3 s of its own output as DAC latents; after a switch, the remainder",
     "No clean enrollment needed; one codec for audio and memory", "NeuroHeed, Pan 2023 (self-enrollment); DAC, Kumar 2023"),
    ("Extractor", "Flow matching on DAC latents, starting at the mixture, 8 steps",
     "Generates only the attended talker (no separate-then-pick)", "Lipman 2023 (flow matching)"),
    ("Learned refiner", "Small T-F mask network after the DAC decoder, trained on −SI-SDR",
     "DAC alone caps SI-SDR at ~+6.8 dB; SI-SDR is the priority", "Standard T-F masking with an SI-SDR loss"),
    ("Confidence gate", "Output = (1 − w)·mixture + w·extracted, w from P(other)",
     "A wrong talker costs ~20 dB; fall back to the mixture when unsure", "Ho & Salimans 2022 (guidance); NeuroHeed+, Pan 2024"),
    ("Fair start", "Both talkers at the same loudness; memory starts on a random talker",
     "Left talker louder in 49 / 60 released files; it biased version 1", "AASD dataset paper, Wang 2026 (RMS normalisation)"),
]
cols = [1.75, 4.0, 3.7, 2.88]
gt = s.shapes.add_table(len(rows) + 1, 4, Inches(0.5), Inches(1.3), Inches(sum(cols)), Inches(0.5 + 0.68 * len(rows)))
gt.name = "Design table"
tb = gt.table
for j, w in enumerate(cols):
    tb.columns[j].width = Inches(w)
tb.rows[0].height = Inches(0.5)
for i in range(1, len(rows) + 1):
    tb.rows[i].height = Inches(0.68)


def fill_cell(c, t, fill, size=12, bold=False, italic=False, color=INK):
    c.fill.solid(); c.fill.fore_color.rgb = rgb(fill)
    c.margin_left = c.margin_right = Inches(0.08); c.margin_top = c.margin_bottom = Inches(0.04)
    c.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = c.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = ""
    r = p.add_run(); r.text = t
    r.font.size, r.font.bold, r.font.italic, r.font.name, r.font.color.rgb = Pt(size), bold, italic, BODY, rgb(color)


for j, h in enumerate(("Choice", "What we did", "Why", "Based on")):
    fill_cell(tb.cell(0, j), h, TEAL, size=13, bold=True, color="FFFFFF")
for i, r in enumerate(rows, 1):
    bg = GREY_T if i % 2 else "FFFFFF"
    for j, t in enumerate(r):
        fill_cell(tb.cell(i, j), t, bg, bold=(j == 0), italic=(j == 3), color=TEAL if j == 0 else INK)
tblPr = gt._element.graphic.graphicData.tbl.tblPr                 # plain table: no built-in banding style
tblPr.set("firstRow", "0"); tblPr.set("bandRow", "0")

# ---------------------------------------------------------------- slide 3: results
s = new_slide("The extractor works; switching holds the loop back",
    "All numbers are the final version: generator, DAC decoder and learned refiner. Left: the extractor alone on "
    "separate 4 s test clips, given 3 s of the target talker's clean audio from elsewhere in the recording; SI-SDR "
    "goes from about 0 to +10.5 dB and it extracts the right talker 99.4 percent of the time. Right: the whole system "
    "on 144 one-minute test recordings, streamed second by second. With the true attention labels it gives +7.0 dB. "
    "The gap to +10.5 dB: in streaming each second comes from the end of a 4 s window with no later audio, the pieces "
    "are crossfaded, and the memory changes at every switch; streaming is the likely cause, not measured yet. When "
    "the EEG decides, the memory is right only half the time: trusting it always gives -5.4 dB, and the gate brings "
    "it to -1.6 dB.")


def bar_chart(name, x, w, title, labels, values, colors, vmin, vmax, unit):
    cd = CategoryChartData(); cd.categories = labels; cd.add_series("SI-SDRi", values)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(1.2), Inches(w), Inches(3.25), cd)
    gf.name = name
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tr = ch.chart_title.text_frame.paragraphs[0].runs[0].font
    tr.size, tr.bold, tr.name, tr.color.rgb = Pt(15), True, BODY, rgb(TEAL)
    pl = ch.plots[0]
    pl.gap_width = 70
    pl.vary_by_categories = False
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format, dl.number_format_is_linked = '+0.0;-0.0', False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.name, dl.font.bold, dl.font.color.rgb = Pt(13), BODY, True, rgb(INK)
    for k, c in enumerate(colors):
        pt = pl.series[0].points[k]
        pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(c)
    va, ca = ch.value_axis, ch.category_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = vmin, vmax, unit
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("D5DFE1"); va.major_gridlines.format.line.width = Pt(0.5)
    va.tick_labels.font.size, va.tick_labels.font.name, va.tick_labels.font.color.rgb = Pt(11), BODY, rgb(INK)
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0", False
    va.format.line.fill.background()
    va.has_title = True
    va.axis_title.text_frame.text = "SI-SDRi (dB)"
    at = va.axis_title.text_frame.paragraphs[0].runs[0].font
    at.size, at.name, at.bold, at.color.rgb = Pt(11), BODY, False, rgb(INK)
    ca.tick_labels.font.size, ca.tick_labels.font.name, ca.tick_labels.font.color.rgb = Pt(12), BODY, rgb(INK)
    ca.format.line.color.rgb = rgb("9FB3B7")
    from pptx.enum.chart import XL_TICK_LABEL_POSITION
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    ca.has_major_gridlines = False


bar_chart("Loop chart", 6.6, 6.2, "Full closed loop (EEG decides)",
          ["Hard", "Gated", "True memory"], [-5.40, -1.59, 7.04], [CORAL, SOFT, GREEN], -8, 10, 4)


def key(x, y, w, head, items):
    """A key: one line per item, its name in bold and what it means."""
    paras = [[(head, {"size": 13, "bold": True, "color": TEAL})]]
    paras += [[(n + ": ", {"size": 13, "bold": True, "color": c}), (d, {"size": 13})] for n, d, c in items]
    tb = text(s, paras, x, y, w, 1.75)
    for para in tb.text_frame.paragraphs[1:]:
        para.space_before = Pt(3)


# left: the extractor of the final version, told the attended talker, against the unprocessed mixture
text(s, "Extractor alone (told the right talker)", 0.5, 1.3, 5.6, 0.4, size=15, bold=True, color=TEAL,
     align=PP_ALIGN.CENTER)
ext = [("SI-SDR", f"0.0 dB", f"+10.5 dB"), ("STOI", "0.66", "0.81"), ("PESQ", "1.75", "2.68"),
       ("Right talker", "–", f"99.4 %")]
gt = s.shapes.add_table(len(ext) + 1, 3, Inches(0.7), Inches(1.85), Inches(5.2), Inches(2.5))
gt.name = "Extractor table"
tb = gt.table
for j, w in enumerate((1.9, 1.5, 1.8)):
    tb.columns[j].width = Inches(w)
for i in range(len(ext) + 1):
    tb.rows[i].height = Inches(0.5)
for j, h in enumerate(("", "Mixture", "Final version")):
    fill_cell(tb.cell(0, j), h, TEAL, size=14, bold=True, color="FFFFFF")
for i, (m, v0, v1) in enumerate(ext, 1):
    bg = GREY_T if i % 2 else "FFFFFF"
    fill_cell(tb.cell(i, 0), m, bg, size=14, bold=True, color=TEAL)
    fill_cell(tb.cell(i, 1), v0, bg, size=14)
    fill_cell(tb.cell(i, 2), v1, bg, size=16, bold=True, color=GREEN)
tblPr = gt._element.graphic.graphicData.tbl.tblPr
tblPr.set("firstRow", "0"); tblPr.set("bandRow", "0")

key(0.5, 4.6, 5.6, "Extractor alone: separate 4 s clips", [
    ("Memory", "clean 3 s of the target talker, from elsewhere", TEAL),
    ("Output", "the whole clip, scored clip by clip", TEAL),
])
key(6.6, 4.6, 6.2, "Full loop: one-minute recordings, streamed", [
    ("Hard", f"always trusts the switch decisions (49.6 % right)", CORAL),
    ("Gated", "falls back to the mixture when unsure", SOFT),
    ("True memory", "true attention labels: the upper bound", GREEN),
])
cb = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(5.8), Inches(12.33), Inches(0.8))
cb.name = "Why the gap"; cb.adjustments[0] = 0.12
cb.fill.solid(); cb.fill.fore_color.rgb = rgb(TEAL_T); cb.line.fill.background(); cb.shadow.inherit = False
text(s, [[("Why +10.5 vs +7.0 dB with a correct memory in both? ", {"bold": True, "color": TEAL}),
          ("The loop streams like real use: each second comes from the end of a 4 s window (no later audio), the "
           "pieces are crossfaded, and the memory changes at every switch. Likely cause; not yet measured.", {})]], 0.7, 5.85, 11.93, 0.7, size=13, anchor=MSO_ANCHOR.MIDDLE)
text(s, [[("SI-SDRi", {"bold": True}), (" = dB cleaner than the mixture (0 = no change). All numbers: final version. "
          "Left: 464 test clips; right: 144 test recordings.", {})]],
     0.5, 6.66, 12.3, 0.3, size=11, color=INK)

# ---------------------------------------------------------------- slide 4: why switching fails + next
s = new_slide("Why switching fails, and what to try next",
    "The extractor is ready: with the right voice it gives +7 to +10 dB. What fails is deciding which voice the person "
    "listens to. First, on recordings the model has not seen, the EEG picks the right voice only 54 percent of the "
    "time, close to a coin flip, against 68 percent on the training recordings. Second, waiting longer helps, but "
    "about 20 seconds are needed to reach 69 percent and people switch every 10 seconds or so. Third, the switch "
    "detector notices about 3 of the 5 switches per minute, and after each miss the system follows the wrong voice. "
    "Fourth, a wrong voice costs about 20 dB while a right one gains about 9, so it must be right two times out of "
    "three just to break even. The next steps all aim at better brain evidence, not a better extractor.")


def column(x, w, head, color, tint, items):
    p = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.25), Inches(w), Inches(4.95))
    p.name = head + " panel"; p.adjustments[0] = 0.04
    p.fill.solid(); p.fill.fore_color.rgb = rgb(tint); p.line.fill.background(); p.shadow.inherit = False
    text(s, head, x + 0.3, 1.4, w - 0.6, 0.5, size=20, bold=True, color=color, font=HEAD)
    for i, (t, d) in enumerate(items):
        y = 2.0 + i * 1.02
        o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.3), Inches(y + 0.03), Inches(0.45), Inches(0.45))
        o.fill.solid(); o.fill.fore_color.rgb = rgb(color); o.line.fill.background(); o.shadow.inherit = False
        tf = o.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        pp = tf.paragraphs[0]; pp.alignment = PP_ALIGN.CENTER
        r = pp.add_run(); r.text = str(i + 1)
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(14), True, BODY, rgb("FFFFFF")
        text(s, [[(t, {"size": 15, "bold": True})], [(d, {"size": 13})]], x + 0.95, y, w - 1.25, 0.95)


column(0.5, 6.0, "Why it fails", CORAL, CORAL_T, [
    ("The EEG barely tells the voices apart", f"New recordings: right 54 % of the time (a coin flip is 50 %)"),
    ("People switch too fast to be sure", f"About 20 s of EEG gives 69 %, but people switch every ~10 s"),
    ("Most switches go unnoticed", "It catches ~3 of 5 switches a minute; after a miss it follows the wrong voice"),
    ("Mistakes cost more than successes earn", f"Right voice +9 dB, wrong voice −20 dB: must be right 2 times in 3"),
])
column(6.83, 6.0, "What to try next", TEAL, TEAL_T, [
    ("Train the matcher for new speech", "Train on some recordings and check on others, so it cannot memorise them"),
    ("Catch more switches", "Train the switch detector on the exact moments people switch"),
    ("Use the switches we do catch", "Add up the evidence since the last detected switch, not over a fixed window"),
    ("Maybe: both ears hear both talkers", f"Direction cues unlock the strongest EEG signal (71 %); changes the task"),
])
cb = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(6.35), Inches(12.33), Inches(0.5))
cb.name = "Takeaway"; cb.adjustments[0] = 0.2
cb.fill.solid(); cb.fill.fore_color.rgb = rgb(TEAL); cb.line.fill.background(); cb.shadow.inherit = False
text(s, "Takeaway: the extractor is ready; better brain evidence is what will move the result.", 0.7, 6.35, 11.93,
     0.5, size=15, bold=True, color="FFFFFF", anchor=MSO_ANCHOR.MIDDLE)

prs.save(OUT)
print("wrote", OUT)
