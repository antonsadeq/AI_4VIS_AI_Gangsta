"""Build the final presentation (PowerPoint + PDF): Phase II, with the Phase I blur result as its motivation.

Same look as the midpoint deck (tools/build_slides.py): 4:3, blue titles, grey blocks, blue square
bullets, JKU logo + page number in the footer. The midpoint script is left untouched; this one is
self-contained so that both decks can be rebuilt independently.

Content follows the course outline for the final presentation: problem context, question,
investigation and findings, AI reflection. Numbers come from notebooks/AI_Gangsta_phase2.ipynb
(and, for the motivating blur result, notebooks/AI_Gangsta_mid_submission.ipynb).

Usage (from the repository root, Windows with PowerPoint installed for the PDF export):
    python tools/build_slides_final.py            # writes presentation/AI_Gangsta_final_slides.{pptx,pdf}
    python tools/build_slides_final.py --no-pdf   # pptx only
"""
import subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "notebooks" / "figures"
P2 = ROOT / "phase2"
OUT = ROOT / "presentation"; OUT.mkdir(exist_ok=True)
ASSETS = OUT / "assets"
LOGO_SMALL = ASSETS / "jku_logo.png"
LOGO_FULL = ASSETS / "jku_logo_full.png"
DERIVED = OUT / "assets" / "derived"; DERIVED.mkdir(exist_ok=True)

BLUE = RGBColor(0x04, 0x6E, 0x98)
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
N_CONTENT = 10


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
    iw, ih = Image.open(path).size
    if w is not None and h is not None:
        s = min(w / iw, h / ih); pw, ph = iw * s, ih * s
        return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    if w is not None:
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), height=Inches(h))


def table(slide, rows, header, x, y, w, col_w, size=11, head_size=12, row_h=None):
    tbl = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w), Inches(0.3 * (len(rows) + 1))).table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for j, h in enumerate(header):
        c = tbl.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = GREY_HEAD
        c.text_frame.paragraphs[0].text = ""; _run(c.text_frame.paragraphs[0], h, head_size, bold=True, color=WHITE)
    for i, row in enumerate(rows, start=1):
        if row_h: tbl.rows[i].height = Inches(row_h)
        for j, t in enumerate(row):
            c = tbl.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = GREY_BODY if i % 2 else WHITE
            c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.03)
            c.text_frame.paragraphs[0].text = ""
            bold = (j == 0)
            _run(c.text_frame.paragraphs[0], t, size, bold=bold, color=BLUE if j == 0 else BLACK)
    return tbl


def content_slide(title, n):
    s = prs.slides.add_slide(BLANK)
    textbox(s, 0.45, 0.22, 9.1, 0.6, [[(title, {"bold": True, "color": BLUE})]], size=22, anchor=MSO_ANCHOR.MIDDLE)
    picture(s, LOGO_SMALL, 0.5, 7.0, h=0.3)
    textbox(s, 8.6, 6.95, 1.0, 0.35, [[(f"{n}/{N_CONTENT}", {"color": FOOT})]], size=11, align=PP_ALIGN.RIGHT)
    return s


def row_bands(path, x0=0, thresh=245):
    """y-ranges of non-white horizontal bands of a figure (used to crop rows out of tall panels)."""
    a = np.asarray(Image.open(path).convert("L"))
    nz = (a[:, x0:] < thresh).mean(1) > 0.002
    bands, start = [], None
    for y, v in enumerate(nz):
        if v and start is None: start = y
        if not v and start is not None: bands.append((start, y)); start = None
    if start is not None: bands.append((start, len(nz)))
    return bands


def stack_rows(src, dst, keep, gap=14, pad=6):
    """crop the given (y0, y1) ranges out of src and stack them vertically into dst."""
    im = Image.open(src).convert("RGB")
    pieces = [im.crop((0, max(0, y0 - pad), im.width, min(im.height, y1 + pad))) for y0, y1 in keep]
    H = sum(p.height for p in pieces) + gap * (len(pieces) - 1)
    out = Image.new("RGB", (im.width, H), "white")
    y = 0
    for p in pieces:
        out.paste(p, (0, y)); y += p.height + gap
    out.save(dst)
    return dst


# ───────────────────────── derived figures (crops of the notebook figures) ─────────────────────────
# Grad-CAM panel: 9 rows (3 groups × 3 plants). Keep the column header and the first plant of each group;
# the first and second kept rows are the same plant (rose2_haricot_0012 #27) before and after blur.
gb = row_bands(P2 / "gradcam" / "gradcam_groups_isolated.png", x0=300)
# bands: title, column header, then (panel, caption) pairs per row
header = gb[1]
rows = [(gb[2 + 2 * k][0], gb[3 + 2 * k][1]) for k in range(9)]
GRADCAM_3 = stack_rows(P2 / "gradcam" / "gradcam_groups_isolated.png", DERIVED / "gradcam_three_rows.png",
                       [header, rows[0], rows[3], rows[6]])
# occlusion panel: keep the column header and the first two plants
ob = row_bands(P2 / "gradcam" / "checks" / "occlusion.png", x0=120)
occ_rows = [(ob[2 + 2 * k][0], ob[3 + 2 * k][1]) for k in range(3)]
OCCLUSION_2 = stack_rows(P2 / "gradcam" / "checks" / "occlusion.png", DERIVED / "occlusion_two_rows.png",
                         [ob[1], occ_rows[0], occ_rows[1]])

# ───────────────────────── slide 0: title ─────────────────────────
s = prs.slides.add_slide(BLANK)
textbox(s, 0.45, 0.45, 9.1, 1.5, [[("WHAT DID A CROP / WEED SEGMENTATION\nMODEL LEARN?", {"bold": True, "color": BLUE})]], size=26)
textbox(s, 0.45, 1.95, 9.1, 1.1, [[("Phase II: opening the box of a DeepLabV3+ (MobileNetV2) soil / crop / weed model\non one behaviour from Phase I — blur turns crop into weed", {"bold": True})]], size=15)
s.shapes.add_picture(str(LOGO_SMALL), Inches(0.45), Inches(3.25), height=Inches(0.9))
textbox(s, 0.45, 4.75, 5.0, 1.4, [[("Anton Sadeq", {})], [("Team AI Gangsta", {"italic": True})],
                                   [("AI & Visualization Lab WS26 — final presentation", {"italic": True})], [("Johannes Kepler University Linz", {"italic": True})]], size=14, space_after=2)
textbox(s, 5.6, 4.75, 4.0, 1.4, [[("Matriculation No.: ", {"bold": True}), ("K12315330", {})],
                                  [("Repository: ", {"bold": True}), ("github.com/antonsadeq/AI_4VIS_AI_Gangsta", {"size": 11})]], size=12, space_after=4)
picture(s, LOGO_FULL, 0.45, 6.4, h=0.8)

# ───────────────────────── 1 problem context ─────────────────────────
s = content_slide("Problem Context: Crop / Weed Segmentation for a Sprayer", 1)
block(s, 0.45, 0.95, 4.45, 2.45, "Task",
      [[("Segment top-down field images into ", {}), ("soil", {"bold": True}), (", ", {}), ("crop", {"bold": True}), (" (beans) and ", {}), ("weed", {"bold": True}), (".", {})],
       B("The sprayer must hit weed and must not hit crop."),
       B("So the errors that matter are crop/weed confusions and missed small weeds, not pixel accuracy (soil is 81 % of pixels)."),
       B("Phase I judged the model from inputs and outputs only; Phase II looks inside the network.")], size=12)
block(s, 5.1, 0.95, 4.45, 2.45, "Data and model",
      [B("300 annotated images, two bean varieties, 800 × 1200 px, RGB rendering of a multispectral camera."),
       B("Fixed split 210 / 30 / 60; only the 60 test images are analysed."),
       B("DeepLabV3+ with MobileNetV2 encoder (4.4 M parameters), a CNN trained by us; test mIoU 0.886."),
       B("Checkpoint model/best.pt; everything in Phase II runs on it with three scripts.")], size=12)
picture(s, FIG / "fig01_input_output.png", 0.45, 3.55, w=9.1, h=3.3)

# ───────────────────────── 2 question, from Phase I ─────────────────────────
s = content_slide("The Question: Blur Turns Crop Into Weed. Why?", 2)
picture(s, FIG / "fig12_perturbation_showcase.png", 0.45, 0.95, w=9.1, h=2.95)
for x, head, big, sub, fill in [
        (0.45, "Blur σ 4", "0.86 → 0.21", "crop IoU; 4.4 M crop pixels become weed (0.14 M unblurred)", MSG_BODY),
        (3.55, "No colour", "0.00", "crop and weed IoU: a grey image contains no vegetation for the model", GREY_BODY),
        (6.65, "Brightness, contrast, mild noise", "< 0.01", "change in test mIoU: the model is robust to everything but detail and colour", GREY_BODY)]:
    bx = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(4.05), Inches(2.9), Inches(1.45))
    bx.fill.solid(); bx.fill.fore_color.rgb = fill; bx.line.fill.background(); bx.shadow.inherit = False
    textbox(s, x + 0.1, 4.07, 2.7, 0.35, [[(head, {"bold": True})]], size=12)
    textbox(s, x + 0.1, 4.37, 2.7, 0.55, [[(big, {"bold": True, "color": BLUE})]], size=24)
    textbox(s, x + 0.1, 4.9, 2.7, 0.6, [[(sub, {"color": FOOT})]], size=10)
block(s, 0.45, 5.6, 9.1, 1.2, "Phase II question",
      [[("Phase I (17 controlled input changes on the 60 test images) read this as “the crop/weed decision rests on fine leaf texture”, a statement about inputs and outputs. Phase II opens the box: ", {}),
        ("where inside the network does the crop evidence live, and where is it lost when the image is blurred?", {"bold": True, "color": BLUE})],
       [("One behaviour, two techniques on one layer, every claim checked.", {"italic": True})]], size=11.5, head_fill=MSG_HEAD, body_fill=MSG_BODY)

# ───────────────────────── 6 Phase II: approach ─────────────────────────
s = content_slide("Phase II: Two Techniques on the Inside of the Network", 3)
block(s, 0.45, 0.95, 4.45, 2.95, "Technique 1 — Grad-CAM on single plants",
      [B([("Internal information: ", {"bold": True}), ("a forward hook stores the last feature map before the classifier (", {}), ("decoder.block2", {"italic": True}), (", 256 channels, stride 4) and its gradient.", {})]),
       B("Score = mean crop logit over one annotated plant; the gradient weights the channels; the weighted sum is rectified and mapped back (Grad-CAM)."),
       B([("Done twice, for the ", {}), ("crop", {"bold": True}), (" and the ", {}), ("weed", {"bold": True}), (" logit: which map covers the plant?", {})])], size=12.5)
block(s, 5.1, 0.95, 4.45, 2.95, "Technique 2 — ASPP output as a feature space",
      [B([("Internal information: ", {"bold": True}), ("the 256-d output of the context module (", {}), ("decoder.aspp", {"italic": True}), (", stride 16) for every 16 × 16 cell centred on an annotated plant pixel: 55 846 cells.", {})]),
       B("PCA of the unblurred cells for the picture; for the number, the weed share among each cell's 20 nearest cells from other images (chance 0.59)."),
       B("Query: the cells of large crops after whole-image blur σ 4.")], size=12.5)
block(s, 0.45, 4.05, 9.1, 1.85, "Experiment design",
      [B([("Three groups, one plant per image, fixed seed: ", {}), ("large crops the model detects", {"bold": True}), (" (5 k to 20 k px), ", {}), ("the same crops after blur σ 4", {"bold": True}), (", and ", {}), ("small crops called weed", {"bold": True}), (" (200 to 1 000 px, no weed within 60 px).", {})]),
       B("Why these: Phase I found the two crop → weed behaviours (blur, small size); the same plant before and after blur isolates the blur effect."),
       B("Grad-CAM can mislead (wrong layer, averaged channel weights, normalisation), so every weakness gets its own check before anything is read.")], size=11.5, head_fill=MSG_HEAD, body_fill=MSG_BODY)
takeaway(s, 0.45, 6.05, 9.1, 0.7, [("Everything is scripted (", {}), ("tools/phase2_*.py", {"italic": True}), (") and reproduced in the Phase II notebook; two techniques, one behaviour, every claim checked.", {})], size=12.5)

# ───────────────────────── 7 Phase II: Grad-CAM result ─────────────────────────
s = content_slide("Grad-CAM: Blur Moves the Evidence From Crop to Weed", 4)
picture(s, GRADCAM_3, 0.45, 0.95, w=6.0, h=4.1)
block(s, 6.6, 0.95, 2.95, 4.1, "Reading (one plant per row)",
      [B([("Detected crop: ", {"bold": True}), ("the crop map covers the leaves, the weed map is dark; crop logit +3.6, weed −2.8.", {})]),
       B([("Same crop, image blurred: ", {"bold": True}), ("the crop map collapses to specks, the weed map covers the same leaves; logits −1.2 / +3.3.", {})]),
       B([("Small crop, no weed near it: ", {"bold": True}), ("no crop evidence on the plant while the neighbouring large crops light up; size is a cue on its own.", {})])], size=11.5)
GC = [("large crop, detected", "96 %", "+3.9 / −2.7", "98 %"),
      ("same crop, image blurred σ 4", "3 %", "−1.5 / +3.8", "6 %"),
      ("small crop, called weed", "19 %", "−0.3 / +1.2", "18 %")]
table(s, GC, ["group (3 plants each, seed 48)", "predicted crop on the plant", "mean logit crop / weed", "crop map beats weed map on … of the plant"],
      0.45, 5.2, 9.1, [3.0, 1.9, 1.9, 2.3], size=10.5, head_size=10.5)

# ───────────────────────── 8 Phase II: checks ─────────────────────────
s = content_slide("Checks: Are the Maps Real? And Is It the Leaf Texture?", 5)
picture(s, OCCLUSION_2, 0.45, 0.95, w=9.1, h=2.65)
block(s, 0.45, 3.7, 4.45, 3.05, "Verified: the maps mean what they show",
      [B([("Hooked layer: ", {"bold": True}), ("256 × 320 × 320, the last map before the classifier.", {})]),
       B([("Weeds scored with the weed logit: ", {"bold": True}), ("weed map wins on 99 to 100 % of large weeds, dark on nearby crops. Class-specific, not “any plant” maps.", {})]),
       B([("Soil scored with the crop logit: ", {"bold": True}), ("crop map 0 % of the image maximum, crop logit about −10. Not a normalisation artefact.", {})]),
       B([("Two more random samples: ", {"bold": True}), ("same direction; blurred crops keep 0.06, 0.41 and 0.35 of their crop evidence. A strong tendency, not a rule.", {})])], size=11)
block(s, 5.1, 3.7, 4.45, 3.05, "Changed our belief: it is not the leaf alone",
      [B([("Plant greyed out → soil 100 %: ", {"bold": True}), ("the crop evidence sits on the plant's own pixels.", {})]),
       B([("Only the plant blurred → stays crop (79 to 100 %). ", {"bold": True}), ("Whole image blurred → weed (94 to 100 %), same three plants.", {})]),
       B("No gradients involved: input manipulation only."),
       B([("So the model reads the plant ", {}), ("against its surroundings", {"bold": True}), ("; losing fine detail everywhere, not on the leaf, makes it weed.", {})])], size=11, head_fill=MSG_HEAD, body_fill=MSG_BODY)

# ───────────────────────── 9 Phase II: layers ─────────────────────────
s = content_slide("Where Is It Lost? The Decision Forms in the ASPP", 6)
LAYERS = [("encoder.features.13 (encoder output, stride 16)", "0.55", "0.52", "no crop/weed preference yet"),
          ("decoder.aspp (ASPP output, stride 16)", "0.99", "0.08", "complete without blur, gone with blur"),
          ("decoder.block2 (decoder, stride 4)", "0.98", "0.06", "carries the ASPP result forward")]
table(s, LAYERS, ["hooked layer", "crop evidence, unblurred", "crop evidence, blur σ 4", "reading"], 0.45, 0.95, 9.1, [3.4, 1.7, 1.7, 2.3], size=11, head_size=11)
textbox(s, 0.45, 2.45, 9.1, 0.4, [[("Same three large crops (seed 48); crop evidence = share of the plant where the crop map beats the weed map.", {"italic": True, "color": FOOT})]], size=10.5)
block(s, 0.45, 2.95, 4.45, 2.9, "What this says",
      [B("At the encoder output the crop and weed maps are indistinguishable with and without blur: the class decision is not made there (Grad-CAM on non-class-specific features is a weak probe, so: no separable evidence, not no information)."),
       B("At the ASPP output the crop evidence is complete and blur removes it. The decoder only repeats it.")], size=13.5)
block(s, 5.1, 2.95, 4.45, 2.9, "Why it fits the local-blur result",
      [B("The ASPP pools multi-scale context (atrous rates 12, 24, 36 plus image-level pooling): it is exactly where the surroundings enter."),
       B("Blurring the plant alone leaves the context intact → crop. Blurring everything changes the context → weed."),
       B("This is why technique 2 looks at the ASPP output.")], size=13.5, head_fill=MSG_HEAD, body_fill=MSG_BODY)
takeaway(s, 0.45, 6.0, 9.1, 0.75, [("Crop evidence lives on the plant; the crop-vs-weed decision is made in the ASPP from the plant and its surroundings.", {"bold": True})], size=13)

# ───────────────────────── 10 Phase II: representation ─────────────────────────
s = content_slide("ASPP Feature Space: Blurred Crops Join the Weed Cloud", 7)
picture(s, P2 / "representation" / "pca_blur.png", 0.45, 0.95, w=9.1, h=3.5)
KNN = [("weed cells, unblurred", "33 027", "0.96", "97 %"),
       ("crop cells, unblurred", "22 819", "0.05", "3 %"),
       ("large crops (≥ 5 000 px), unblurred", "14 186", "0.03", "1 %"),
       ("large crops, image blurred σ 4", "14 186", "0.76", "78 %  (classifier calls 79 % weed)"),
       ("small crops (< 1 000 px), unblurred", "865", "0.25", "21 %")]
table(s, KNN, ["cells", "n", "weed share among 20 nearest cells", "cells with a weed majority"], 0.45, 4.6, 5.9, [2.4, 0.7, 1.4, 1.4], size=10, head_size=10)
block(s, 6.5, 4.6, 3.05, 2.15, "Reading",
      [B("Crop and weed are almost perfectly separated at the ASPP output; PC 1 alone does it."),
       B("After blur the same large-crop cells sit in the weed cloud: 78 % with a weed majority, matching the 79 % the classifier calls weed."),
       B("Small crops sit in between (21 %): the representational side of “small crops are called weed”.")], size=10.5, head_fill=MSG_HEAD, body_fill=MSG_BODY)

# ───────────────────────── 11 findings ─────────────────────────
s = content_slide("Findings: What the Model Learned", 8)
block(s, 0.45, 0.95, 9.1, 2.6, "Answer to the Phase II question",
      [B([("The crop evidence is on the plant", {"bold": True}), (" (greying it out gives soil), but the ", {}), ("crop-vs-weed decision is made in the ASPP from the plant and its surroundings", {"bold": True}), (": remove fine detail everywhere and a large crop becomes a weed in the representation and in the output; remove it on the plant alone and it stays crop.", {})]),
       B([("The two techniques agree: ", {"bold": True}), ("Grad-CAM shows the evidence switching from the crop to the weed logit on the same pixels; the feature space shows the same cells moving from the crop cloud to the weed cloud.", {})]),
       B([("Size is a cue on its own: ", {"bold": True}), ("isolated small crops get no crop evidence and sit between the two clouds.", {})])], size=13)
block(s, 0.45, 3.7, 4.45, 2.2, "Phase I assumption, revised",
      [[("Before: ", {"bold": True}), ("“fine leaf texture decides crop vs weed”.", {})],
       [("After: ", {"bold": True}), ("“fine detail of plant ", {}), ("and", {"italic": True}), (" surroundings, pooled by the ASPP, decides crop vs weed”, and the blur effect is a strong tendency with plant-dependent strength, not a complete flip.", {})]], size=12.5, head_fill=MSG_HEAD, body_fill=MSG_BODY)
block(s, 5.1, 3.7, 4.45, 2.2, "For the sprayer, and what was left out",
      [B("A defocused or low-resolution camera, or motion blur, turns the crop row into weeds, confidently."),
       B("Not done, by choice: other layers, other checkpoints, training trajectory, other perturbations; the small-crop behaviour is reported, not pursued.")], size=12.5)
takeaway(s, 0.45, 6.05, 9.1, 0.7, [("One behaviour, two techniques, six checks: the texture story of Phase I survives as a context story located in one module.", {"bold": True})], size=13)

# ───────────────────────── 12 GenAI ─────────────────────────
s = content_slide("AI Reflection: Human-Led Phase II, AI-Written Scripts", 9)
block(s, 0.45, 0.95, 4.45, 2.9, "Done by me",
      [B("The question, what to debug, and the limit: one behaviour, two techniques, nothing more."),
       B("The experiment design: the three plant groups, the same plant before and after blur, the checks."),
       B("Every decision and interpretation; the notebook and almost all of its text; validation of every output.")], size=13)
block(s, 5.1, 0.95, 4.45, 2.9, "Done with Claude Code",
      [B("The three analysis scripts, written from my plan; I ran, validated and changed them where needed."),
       B("Drafts of the validation protocol and the README; this deck from the notebook figures."),
       B("Most helpful: a working hook-and-Grad-CAM script in minutes. Least helpful: interpretation, which I had to check against the figures every time.")], size=13)
block(s, 0.45, 3.95, 9.1, 2.35, "Where my intervention mattered, with examples",
      [B([("Metric: ", {"bold": True}), ("the AI's first Grad-CAM measure (“map mass inside the plant”) was misleading, because a class map covers every crop in the image; it was replaced by crop-map-versus-weed-map on the same plant.", {})]),
       B([("Sample: ", {"bold": True}), ("the first small-crop sample sat entirely inside weed patches; the isolated-small-crop rule was added before anything was read.", {})]),
       B([("Scope: ", {"bold": True}), ("a wider technique 2 (size bins, second checkpoint, scikit-learn) was cut to one figure and one table on the blur effect.", {})]),
       B([("Reading: ", {"bold": True}), ("“leaf texture” became “scene detail pooled by the ASPP” only after the local-blur and layer checks, not on the AI's first proposal.", {})])], size=11.5, head_fill=MSG_HEAD, body_fill=MSG_BODY)
textbox(s, 0.45, 6.35, 9.1, 0.55, [[("Rule that held in both phases: AI builds and runs, I decide and verify; every number in a title must be printed by code. ", {"bold": True}),
                                    ("Details: AI_INTERACTION_RECORD.md, GENAI_REFLECTION.md", {})]], size=11, align=PP_ALIGN.CENTER)

# ───────────────────────── 13 summary ─────────────────────────
s = content_slide("Summary", 10)
block(s, 0.45, 0.95, 9.1, 2.3, "What was done",
      [B("One behaviour from Phase I: whole-image blur σ 4 turns crop into weed (crop IoU 0.86 → 0.21)."),
       B("Grad-CAM on single plants, validated by positive and negative controls, occlusion, local blur, two more samples and three layers."),
       B("The ASPP output as a feature space: PCA for the picture, nearest neighbours for the number.")], size=16)
block(s, 0.45, 3.4, 9.1, 2.6, "What the model learned",
      [B("The crop evidence lives on the plant; the crop-vs-weed decision forms in the ASPP from the plant and its surroundings."),
       B("Blurring everything moves a large crop into the weed cloud and the weed output; blurring the plant alone leaves it crop."),
       B("Phase I's “fine leaf texture” becomes “fine detail of the scene at the scale the ASPP pools”; a defocused camera turns the crop row into weeds.")], size=16, head_fill=MSG_HEAD, body_fill=MSG_BODY)
takeaway(s, 0.45, 6.15, 9.1, 0.6, [("Repository: notebooks, scripts, figures, validation protocol and AI files — github.com/antonsadeq/AI_4VIS_AI_Gangsta", {})], size=12)

pptx_path = OUT / "AI_Gangsta_final_slides.pptx"
prs.save(pptx_path)
print("wrote", pptx_path)

# ───────────────────────── PDF export via PowerPoint ─────────────────────────
pdf_path = OUT / "AI_Gangsta_final_slides.pdf"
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
