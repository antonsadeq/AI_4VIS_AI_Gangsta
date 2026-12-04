"""Build the midpoint presentation (PowerPoint + PDF) from the notebook figures.

Layout follows the Beamer look of the author's seminar slides (4:3, blue titles, grey blocks,
blue square bullets, JKU logo + page number in the footer).

Usage (from the repository root, Windows with PowerPoint installed for the PDF export):
    python tools/build_slides.py            # writes presentation/AI_Gangsta_midpoint_slides.{pptx,pdf}
"""
import subprocess, sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "notebooks" / "figures"
OUT = ROOT / "presentation"; OUT.mkdir(exist_ok=True)
ASSETS = OUT / "assets"
LOGO_SMALL = ASSETS / "jku_logo.png"
LOGO_FULL = ASSETS / "jku_logo_full.png"

BLUE = RGBColor(0x04, 0x6E, 0x98)        # title + bullet colour of the template
GREY_HEAD = RGBColor(0x5A, 0x5A, 0x5A)
GREY_BODY = RGBColor(0xF0, 0xF0, 0xF0)
MSG_HEAD = RGBColor(0x9C, 0x47, 0x7B)
MSG_BODY = RGBColor(0xF0, 0xE3, 0xEB)
TAKE_BODY = RGBColor(0xFA, 0xEB, 0xF0)
BLACK = RGBColor(0, 0, 0); WHITE = RGBColor(255, 255, 255); FOOT = RGBColor(0x5A, 0x5A, 0x5A)
FONT = "Arial"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(10), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 10.0, 7.5
N_CONTENT = 9


# ───────────────────────── helpers ─────────────────────────
def _run(p, text, size, bold=False, color=BLACK, italic=False):
    r = p.add_run(); r.text = text
    f = r.font; f.size = Pt(size); f.bold = bold; f.italic = italic; f.name = FONT; f.color.rgb = color
    return r


def textbox(slide, x, y, w, h, paras, size=12, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0.05, space_after=4):
    """paras: list of items; an item is a string, or a list of (text, {bold, color, size, italic}) runs,
    or a dict {"bullet": True, "runs": [...]} for a blue-square bullet line."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin); tf.margin_top = tf.margin_bottom = Inches(margin)
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(space_after)
        bullet = isinstance(item, dict) and item.get("bullet")
        runs = item["runs"] if isinstance(item, dict) else item
        if bullet:
            _run(p, "■  ", size * 0.6, color=BLUE)
        if isinstance(runs, str):
            _run(p, runs, size)
        else:
            for text, opt in runs:
                _run(p, text, opt.get("size", size), opt.get("bold", False), opt.get("color", BLACK), opt.get("italic", False))
    return tb


def B(text, **opt):
    """bullet line"""
    return {"bullet": True, "runs": [(text, opt)] if isinstance(text, str) else text}


def block(slide, x, y, w, h, head, paras, size=12, head_fill=GREY_HEAD, body_fill=GREY_BODY, head_h=0.34):
    hd = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(head_h))
    hd.fill.solid(); hd.fill.fore_color.rgb = head_fill; hd.line.fill.background(); hd.shadow.inherit = False
    tf = hd.text_frame; tf.margin_left = Inches(0.1); tf.margin_top = tf.margin_bottom = Inches(0.02); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _run(tf.paragraphs[0], head, 13, bold=True, color=WHITE)
    bd = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + head_h), Inches(w), Inches(h - head_h))
    bd.fill.solid(); bd.fill.fore_color.rgb = body_fill; bd.line.fill.background(); bd.shadow.inherit = False
    textbox(slide, x + 0.05, y + head_h + 0.04, w - 0.1, h - head_h - 0.08, paras, size=size, margin=0.05)


def takeaway(slide, x, y, w, h, runs, size=15):
    bx = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    bx.fill.solid(); bx.fill.fore_color.rgb = TAKE_BODY; bx.line.color.rgb = RGBColor(0x40, 0x40, 0x40); bx.line.width = Pt(0.75); bx.shadow.inherit = False
    textbox(slide, x + 0.1, y, w - 0.2, h, [runs], size=size, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def picture(slide, path, x, y, w=None, h=None):
    """place an image inside a box (x, y, w, h), preserving aspect ratio, centred."""
    iw, ih = Image.open(path).size
    if w is not None and h is not None:
        s = min(w / iw, h / ih); pw, ph = iw * s, ih * s
        return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    if w is not None:
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), height=Inches(h))


def content_slide(title, n):
    s = prs.slides.add_slide(BLANK)
    textbox(s, 0.45, 0.22, 9.1, 0.6, [[(title, {"bold": True, "color": BLUE})]], size=22, anchor=MSO_ANCHOR.MIDDLE)
    picture(s, LOGO_SMALL, 0.5, 7.0, h=0.3)
    textbox(s, 8.6, 6.95, 1.0, 0.35, [[(f"{n}/{N_CONTENT}", {"color": FOOT})]], size=11, align=PP_ALIGN.RIGHT)
    return s


# ───────────────────────── slide 0: title ─────────────────────────
s = prs.slides.add_slide(BLANK)
textbox(s, 0.45, 0.45, 9.1, 1.5, [[("HOW DOES A CROP / WEED SEGMENTATION\nMODEL BEHAVE?", {"bold": True, "color": BLUE})]], size=26)
textbox(s, 0.45, 1.95, 9.1, 1.0, [[("Phase I: a black-box behaviour analysis of a DeepLabV3+ (MobileNetV2)\nsoil / crop / weed segmentation model", {"bold": True})]], size=16)
chev = s.shapes.add_picture(str(LOGO_SMALL), Inches(0.45), Inches(3.25), height=Inches(0.9))
textbox(s, 0.45, 4.75, 5.0, 1.4, [[("Anton Sadeq", {})], [("Team AI Gangsta", {"italic": True})],
                                   [("AI & Visualization Lab WS26 — midpoint submission", {"italic": True})], [("Johannes Kepler University Linz", {"italic": True})]], size=14, space_after=2)
textbox(s, 5.6, 4.75, 4.0, 1.4, [[("Matriculation No.: ", {"bold": True}), ("K12315330", {})],
                                  [("Repository: ", {"bold": True}), ("github.com/antonsadeq/AI_4VIS_AI_Gangsta", {"size": 11})],
                                  [("Pair: ", {"bold": True}), ("GenAI-aided (single active member)", {})]], size=12, space_after=4)
picture(s, LOGO_FULL, 0.45, 6.4, h=0.8)

# ───────────────────────── 1 problem context ─────────────────────────
s = content_slide("Problem Context: Crop / Weed Segmentation", 1)
block(s, 0.45, 0.95, 4.45, 2.45, "Task",
      [[("Segment top-down field images into ", {}), ("soil", {"bold": True}), (", ", {}), ("crop", {"bold": True}), (" (beans) and ", {}), ("weed", {"bold": True}), (".", {})],
       B("The sprayer must hit weed and must not hit crop."),
       B("So the errors that matter are crop/weed confusions and missed small weeds, not pixel accuracy (soil is 81 % of pixels)."),
       B("Phase I: judge the model from inputs and outputs only.")], size=12)
block(s, 5.1, 0.95, 4.45, 2.45, "Data and model",
      [B("300 annotated images, two bean varieties, 800 × 1200 px, RGB rendering of a multispectral camera."),
       B("Fixed split 210 / 30 / 60; only the 60 test images are analysed."),
       B("DeepLabV3+ with MobileNetV2 encoder (4.4 M parameters), trained by us; test mIoU 0.886."),
       B("Team: one active member, so only the GenAI-aided pair exists.")], size=12)
picture(s, FIG / "fig01_input_output.png", 0.45, 3.55, w=9.1, h=3.3)

# ───────────────────────── 2 questions ─────────────────────────
s = content_slide("What We Examine: Six Questions About the Model", 2)
QUESTIONS = [("Q1", "Is the aggregate score (mIoU 0.886) representative of single images?", "image level: per-image IoU on the 60 test images"),
             ("Q2", "Where does the model fail: which images, which objects?", "image and object level: IoU vs class pixel count; every annotated plant as a connected component; crop-free images; greenness of “false plants”"),
             ("Q3", "Are crop ↔ weed confusions boundary noise or whole plants?", "pixel level: distance of every wrong pixel to the nearest annotation boundary"),
             ("Q4", "Does the model’s confidence flag its errors?", "pixel level: softmax confidence vs error, calibration, confidence per error type"),
             ("Q5", "Which input properties drive the decisions?", "perturbation probe: 17 controlled changes of the test images (blur, brightness, contrast, noise, colour, resolution, flip)"),
             ("Q6", "Does the bean variety matter?", "image level: scores per variety, weed density held constant")]
tbl = s.shapes.add_table(len(QUESTIONS) + 1, 3, Inches(0.45), Inches(1.0), Inches(9.1), Inches(4.7)).table
tbl.columns[0].width = Inches(0.55); tbl.columns[1].width = Inches(4.0); tbl.columns[2].width = Inches(4.55)
for j, h in enumerate(["", "Question", "How it is examined"]):
    c = tbl.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = GREY_HEAD
    c.text_frame.paragraphs[0].text = ""; _run(c.text_frame.paragraphs[0], h, 12, bold=True, color=WHITE)
for i, row in enumerate(QUESTIONS, start=1):
    for j, t in enumerate(row):
        c = tbl.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = GREY_BODY if i % 2 else WHITE
        c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.03)
        c.text_frame.paragraphs[0].text = ""; _run(c.text_frame.paragraphs[0], t, 11, bold=(j == 0), color=BLUE if j == 0 else BLACK)
takeaway(s, 0.45, 5.9, 9.1, 0.8, [("Black box throughout: ", {"bold": True}), ("inputs and outputs only, on the 60 untouched test images. ", {}),
                                   ("Three granularities: image → object → pixel.", {})], size=14)

# ───────────────────────── 3 Q1/Q2 image level ─────────────────────────
s = content_slide("Q1–Q2: One Score Hides Sparse Images", 3)
picture(s, FIG / "fig05_iou_vs_pixels.png", 0.45, 1.0, w=6.1, h=2.75)
picture(s, FIG / "fig04_per_image_miou.png", 0.45, 3.85, w=6.1, h=2.95)
block(s, 6.75, 1.0, 2.8, 3.2, "What the test split says",
      [B([("mIoU 0.886", {"bold": True}), (" is pixel-weighted; the median image scores ", {}), ("0.82", {"bold": True}), (", the worst ", {}), ("0.63", {"bold": True}), (".", {})]),
       B([("Per-class IoU tracks the class's pixel count in the image (r ≈ 0.9).", {})]),
       B("Weed is sparse in many images, crop in a few: sparse weed is the common failure.")], size=12.5)
block(s, 6.75, 4.35, 2.8, 2.45, "Crop-free images",
      [B("Crop had the largest loss weight, so false crop on bare-soil images was a natural suspicion."),
       B([("The model predicts ", {}), ("zero", {"bold": True}), (" crop pixels on all five crop-free test images.", {})])], size=12.5, head_fill=MSG_HEAD, body_fill=MSG_BODY)

# ───────────────────────── 4 object level ─────────────────────────
s = content_slide("Q2: Small Weeds Missed, Small Crops Called Weed", 4)
picture(s, FIG / "fig06_object_detection_by_size.png", 0.45, 0.95, w=9.1, h=3.45)
block(s, 0.45, 4.55, 4.45, 2.2, "Object level (12 082 annotated plants)",
      [B([("Plants above 1 000 px are found in ", {}), ("> 97 %", {"bold": True}), (" of cases, both classes.", {})]),
       B([("Small weeds are ", {}), ("missed", {"bold": True}), (": a third of those under 50 px.", {})]),
       B([("Small crops are ", {}), ("called weed", {"bold": True}), (": half of those between 50 and 200 px.", {})])], size=13)
block(s, 5.1, 4.55, 4.45, 2.2, "Why it matters",
      [B("Half of all annotated weeds are under 50 px but hold 2 % of weed pixels: pixel IoU looks fine, seedlings are lost."),
       B("A size prior: a small green object is a weed. The sprayer hits small crops.")], size=13, head_fill=MSG_HEAD, body_fill=MSG_BODY)

# ───────────────────────── 5 false plants ─────────────────────────
s = content_slide("Q2: False Plants Are Boundary Dilation", 5)
picture(s, FIG / "fig07_false_plants.png", 0.45, 0.95, w=9.1, h=3.2)
block(s, 0.45, 4.3, 4.45, 2.45, "A midpoint claim, tested and retracted",
      [B("At the midpoint I suggested, from one image, that much of the weed error was seedlings the annotation does not mark."),
       B([("Over the whole test split: ", {}), ("96 %", {"bold": True}), (" of false-plant pixels are a thin halo around annotated plants; isolated blobs are ", {}), ("4 %", {"bold": True}), (".", {})])],
      size=13, head_fill=MSG_HEAD, body_fill=MSG_BODY)
block(s, 5.1, 4.3, 4.45, 2.45, "What the greenness control adds",
      [B("Isolated blobs are as faint as the small weeds the model misses, and fainter than the ones it detects."),
       B([("Missed small weeds are the ", {}), ("faint", {"bold": True}), (" ones (median greenness 0.20 vs 0.39): a colour-signal threshold, not only a size threshold.", {})])], size=13)

# ───────────────────────── 6 swaps + confidence ─────────────────────────
s = content_slide("Q3–Q4: Swaps Are Whole Plants, and Confident", 6)
picture(s, FIG / "fig10_confidence_by_error_type.png", 0.45, 1.0, w=5.6, h=2.6)
picture(s, FIG / "fig08_error_types_boundary.png", 0.45, 3.75, w=5.6, h=2.3)
block(s, 6.25, 1.0, 3.3, 2.75, "Boundary or whole plants?",
      [B([("93 %", {"bold": True}), (" of all wrong pixels lie within 3 px of an annotation boundary.", {})]),
       B("Soil/vegetation errors: 90–100 % boundary. Crop ↔ weed swaps: a fifth to a quarter interior, i.e. plant parts or whole small plants.")], size=12.5)
block(s, 6.25, 3.9, 3.3, 2.85, "Does confidence help?",
      [B([("Well calibrated (ECE 0.013): the ", {}), ("6 %", {"bold": True}), (" of pixels below 0.9 confidence hold ", {}), ("68 %", {"bold": True}), (" of all errors.", {})]),
       B([("But crop → weed is the ", {}), ("most confident", {"bold": True}), (" error: 29 % of its pixels above 0.95.", {})])], size=12.5, head_fill=MSG_HEAD, body_fill=MSG_BODY)

# ───────────────────────── 7 perturbations ─────────────────────────
s = content_slide("Q5: Texture → Crop vs Weed, Colour → Plant vs Soil", 7)
picture(s, FIG / "fig12_perturbation_showcase.png", 0.45, 0.95, w=9.1, h=2.95)
for k, (x, head, big, sub, fill) in enumerate([
        (0.45, "Blur σ 4", "0.86 → 0.21", "crop IoU; most crop pixels become weed (4.4 M swapped vs 0.14 M)", MSG_BODY),
        (3.55, "No colour", "0.00", "crop and weed IoU: a grey image contains no vegetation for the model", MSG_BODY),
        (6.65, "Brightness ±40 %, mild noise", "< 0.01", "change in test mIoU; the per-image stretch and augmentation work", GREY_BODY)]):
    bx = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(4.1), Inches(2.9), Inches(1.75))
    bx.fill.solid(); bx.fill.fore_color.rgb = fill; bx.line.fill.background(); bx.shadow.inherit = False
    textbox(s, x + 0.1, 4.12, 2.7, 0.35, [[(head, {"bold": True})]], size=12)
    textbox(s, x + 0.1, 4.42, 2.7, 0.6, [[(big, {"bold": True, "color": BLUE})]], size=26)
    textbox(s, x + 0.1, 5.02, 2.7, 0.8, [[(sub, {"color": FOOT})]], size=10.5)
takeaway(s, 0.45, 6.0, 9.1, 0.75, [("17 controlled input changes on the 60 test images. ", {}), ("When the texture cue is gone, the model defaults to weed, confidently.", {"bold": True})], size=13)

# ───────────────────────── 8 outcomes ─────────────────────────
s = content_slide("Outcomes: What the Model Showed", 8)
OUTCOMES = [("Q1", "Is the aggregate score representative of single images?", "No. Median image 0.82, worst 0.63 against 0.886; the score is pixel-weighted."),
            ("Q2", "Where does the model fail?", "Wherever a class is sparse: small weeds are missed, small crops are called weed. No false crop on crop-free images; the false-plant error is a halo around real plants, not missing annotation."),
            ("Q3", "Boundary noise or whole plants?", "Whole small plants. 93 % of all errors are boundary pixels; the crop ↔ weed swaps have the largest interior share."),
            ("Q4", "Does confidence flag the errors?", "For boundary errors yes: 68 % of errors sit below 0.9 confidence. Crop → weed is the most confident error."),
            ("Q5", "Which input properties drive the decisions?", "Colour decides plant vs soil (grey image: no vegetation); fine texture decides crop vs weed (blur: crop becomes weed). Brightness, contrast, mild noise: no effect."),
            ("Q6", "Does the variety matter?", "No. The gap is a weed-density effect and reverses once density is controlled.")]
tbl = s.shapes.add_table(len(OUTCOMES) + 1, 3, Inches(0.45), Inches(1.0), Inches(9.1), Inches(4.7)).table
tbl.columns[0].width = Inches(0.55); tbl.columns[1].width = Inches(2.9); tbl.columns[2].width = Inches(5.65)
for j, h in enumerate(["", "Question", "Outcome"]):
    c = tbl.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = GREY_HEAD
    c.text_frame.paragraphs[0].text = ""; _run(c.text_frame.paragraphs[0], h, 12, bold=True, color=WHITE)
for i, row in enumerate(OUTCOMES, start=1):
    for j, t in enumerate(row):
        c = tbl.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = GREY_BODY if i % 2 else WHITE
        c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.03)
        c.text_frame.paragraphs[0].text = ""; _run(c.text_frame.paragraphs[0], t, 11, bold=(j == 0), color=BLUE if j == 0 else BLACK)
takeaway(s, 0.45, 5.9, 9.1, 0.85, [("The model finds plants by colour and tells crop from weed by fine texture; without texture it defaults to weed, confidently. ", {"bold": True}),
                                    ("None of this is visible in a score table; all of it matters for the sprayer.", {})], size=12.5)

# ───────────────────────── 9 GenAI ─────────────────────────
s = content_slide("How GenAI Was Used, and What Needed Validation", 9)
block(s, 0.45, 1.0, 4.45, 3.1, "Done by me (no AI)",
      [B("Model, training pipeline and dataset preparation (before the course)."),
       B("Scope: one model, black box, test split only; the six questions."),
       B("Every decision on what to cut, what to add, what matters for spraying."),
       B("Video and recording.")], size=13)
block(s, 5.1, 1.0, 4.45, 3.1, "Done with Claude Code (AI as collaborator)",
      [B("Inference and evaluation scripts, perturbation runs, ONNX export."),
       B("Chart forms proposed and implemented; I chose, redirected and re-read every figure."),
       B("Critique of the midpoint notebook against the course description."),
       B("Drafts of notebook text, README, AI record, reflection and these slides; I edited.")], size=13)
block(s, 0.45, 4.25, 9.1, 2.0, "What needed my validation, and why",
      [B([("Scores: ", {"bold": True}), ("nothing was analysed until the scripts reproduced the archived test mIoU (within 2e-5).", {})]),
       B([("Data: ", {"bold": True}), ("a look-alike dataset copy had crop and weed colours swapped; caught by a fingerprint check.", {})]),
       B([("Claims: ", {"bold": True}), ("two figure titles over-claimed; one interpretation (unannotated seedlings) was generalised from one image and retracted after testing.", {})]),
       B([("Scope: ", {"bold": True}), ("repeated proposals to widen (other encoders, six-band model) were rejected.", {})])], size=12.5, head_fill=MSG_HEAD, body_fill=MSG_BODY)
textbox(s, 0.45, 6.35, 9.1, 0.5, [[("Record of prompts and decisions: ", {"bold": True}), ("AI_INTERACTION_RECORD.md", {}), ("   ·   Reflection: ", {"bold": True}), ("GENAI_REFLECTION.md", {})]], size=11.5, align=PP_ALIGN.CENTER)

pptx_path = OUT / "AI_Gangsta_midpoint_slides.pptx"
prs.save(pptx_path)
print("wrote", pptx_path)

# ───────────────────────── PDF export via PowerPoint ─────────────────────────
pdf_path = OUT / "AI_Gangsta_midpoint_slides.pdf"
import os, time
tmp_pdf = OUT / f"_export_{int(time.time())}.pdf"
for old in OUT.glob("_export_*.pdf"):
    try: old.unlink()
    except PermissionError: pass
ps = f'''
$ErrorActionPreference = "Stop"
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open("{pptx_path}", $true, $false, $false)
$pres.SaveAs("{tmp_pdf}", 32)
$pres.Close(); $app.Quit()
'''
if "--no-pdf" not in sys.argv:
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if r.returncode != 0 or not tmp_pdf.exists():
        sys.exit("pdf export FAILED:\n" + r.stderr[-1500:])
    try:
        tmp_pdf.replace(pdf_path)
    except PermissionError:
        sys.exit(f"pdf export FAILED: {pdf_path} is locked (open in a viewer?); the new export is at {tmp_pdf}")
    print("pdf export: ok ->", pdf_path)
