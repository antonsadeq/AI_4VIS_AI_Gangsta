"""Generate the Phase II notebook (unexecuted). The notebook runs the Phase II scripts in tools/ and shows
their figures and tables; no analysis code lives in the notebook itself.

Usage (repository root):
    python tools/build_notebook_phase2.py notebooks/AI_Gangsta_phase2.ipynb
    cd notebooks && python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 AI_Gangsta_phase2.ipynb
"""
import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# What did the model learn? — Phase II (final submission)

**Team:** *AI Gangsta* · **Author:** Anton Sadeq (single active member) · **Model:** DeepLabV3+ with MobileNetV2 encoder, `model/best.pt`, test split (60 images)

**Scope, by choice.** One behaviour from Phase I, two techniques on one layer, every result checked. Phase I showed that blurring the input turns crop into weed; Phase II asks **where inside the network the crop evidence lives and where it is lost**. Nothing else is attempted.

**How this notebook works.** All analysis code is in three scripts under `tools/`; this notebook runs them with `%run`, shows their figures and tables, and explains them. The scripts can equally be run from the command line (section 6).

| Section | Script | Technique |
|---|---|---|
| 1 | — | the question, from Phase I |
| 2 | `tools/phase2_gradcam.py` | Grad-CAM on single plants (attribution) |
| 3 | `tools/phase2_gradcam_checks.py` | six validation checks of technique 1 |
| 4 | `tools/phase2_representation.py` | the ASPP output as a feature space (PCA, nearest neighbours) |
| 5 | — | answer, limitations |
| 6 | — | software used and why, reproduction |
''')

code(r'''
import sys, platform
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().resolve()
while not (ROOT / "splits").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
assert (ROOT / "splits").is_dir(), "run this notebook from inside the repository"
P2 = ROOT / "phase2"
def show(path, width=1000): display(Image(filename=str(path), width=width))
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
print("repository root:", ROOT)
''')

md(r'''
## 1. The question, from Phase I

Phase I (notebook `AI_Gangsta_mid_submission.ipynb`, section 3.6) ran the model on 17 controlled modifications of the test images. Brightness, contrast and mild noise changed nothing; removing colour removed all vegetation; and **blurring the image with σ 4 turned crop into weed**: crop IoU fell from 0.86 to 0.21 and 4.4 M crop pixels were predicted as weed. Phase I read this as "the crop/weed decision rests on fine leaf texture".

That is a statement about inputs and outputs. Phase II opens the box: where is the crop evidence inside the network, and what happens to it under blur?
''')

code(r'''
ps = pd.read_csv(ROOT / "predictions" / "perturbations" / "summary.csv").set_index("condition")
display(ps.loc[["identity", "blur_s2", "blur_s4"], ["mIoU", "IoU_crop", "IoU_weed", "crop_as_weed", "weed_as_crop"]].round(3))
show(ROOT / "notebooks" / "figures" / "fig12_perturbation_showcase.png", width=1100)
''')

md(r'''
## 2. Technique 1 — Grad-CAM on single plants

**What.** A forward hook stores the output of `decoder.block2` (256 channels at stride 4, the last feature map before the 1 × 1 classifier). For one annotated plant, the score is the mean *crop* logit over the plant's pixels; its gradient with respect to the stored features weights the channels, the weighted sum is rectified and mapped back to the image (Grad-CAM). The same is done with the *weed* logit, so every plant gets a crop map and a weed map, and the question is which one covers the plant.

**Why this technique.** It is the standard attribution method for convolutional networks, it works on a segmentation model once the score is restricted to one plant, and it needs nothing but the checkpoint. Its known weakness, channel weights that are global averages, is handled by always comparing the crop map with the weed map on the same plant instead of reading a map on its own.

**Which plants.** Three groups, one plant per image, fixed seed: large crops the model detects (5 k to 20 k px), the same crops after blurring the whole image with σ 4, and small crops (200 to 1 000 px) that the model calls weed. For the small crops the option `--isolated-small` keeps only plants with less than 10 % weed in a 60 px margin, so that "small" is not confused with "inside a weed patch".
''')

code(r'''
%run ../tools/phase2_gradcam.py --isolated-small --tag _isolated
''')

code(r'''
show(P2 / "gradcam" / "gradcam_groups_isolated.png", width=1000)
pl = pd.read_csv(P2 / "gradcam" / "plants_isolated.csv")
display(pl.groupby("group")[["pred_crop_frac", "pred_weed_frac", "mean_logit_crop", "mean_logit_weed", "crop_evidence_share", "weed_in_context"]].mean().round(2))
''')

md(r'''
**Reading.** On a detected crop the crop map covers the leaf area and the weed map is dark on it; the crop map beats the weed map on about 98 % of the plant. After whole-image blur the crop map collapses to a few specks and the weed map covers the same leaves (crop evidence on about 6 % of the plant, logits flip from +4 / −3 to −1.5 / +4). Small crops get no crop evidence even with no weed around them, while the crop map lights up the neighbouring large crops: size is a cue on its own.

## 3. Validation of technique 1

Six checks, each a command with its output recorded in `phase2/gradcam/VALIDATION_PROTOCOL.md`. They are re-run here. 1: the hooked layer has the expected shape (see `scripts/inspect_model.py --depth 3`, recorded in the protocol). 2 to 6 below.
''')

code(r'''
# 2. positive control: large annotated WEEDS scored with the weed logit; the weed map must win
%run ../tools/phase2_gradcam_checks.py positive
display(pd.read_csv(P2 / "gradcam" / "checks" / "positive_control.csv").round(2))
''')

code(r'''
# 3. negative control: soil boxes scored with the crop logit; the crop map must be empty
%run ../tools/phase2_gradcam_checks.py negative
display(pd.read_csv(P2 / "gradcam" / "checks" / "negative_control.csv").round(2))
''')

code(r'''
# 4. occlusion and local blur, no gradients involved: grey the plant out / blur only the plant
%run ../tools/phase2_gradcam_checks.py occlusion
show(P2 / "gradcam" / "checks" / "occlusion.png", width=1100)
oc = pd.read_csv(P2 / "gradcam" / "checks" / "occlusion.csv")
display(oc[["id", "area", "original_pred_crop", "plant_greyed_pred_soil", "plant_blurred_only_pred_crop", "plant_blurred_only_pred_weed"]].round(2))
''')

code(r'''
# 5. seed stability: two further plant samples (same selection rules)
%run ../tools/phase2_gradcam.py --seed 1 --isolated-small --tag _seed1
%run ../tools/phase2_gradcam.py --seed 2 --isolated-small --tag _seed2
seeds = pd.concat([pd.read_csv(P2 / "gradcam" / f"plants{t}.csv").assign(seed=s) for t, s in [("_isolated", 48), ("_seed1", 1), ("_seed2", 2)]])
display(seeds.pivot_table(index="group", columns="seed", values="crop_evidence_share", aggfunc="mean").round(2))
''')

code(r'''
# 6. other layers: the same large crops, with and without blur, hooked at three depths
%run ../tools/phase2_gradcam_checks.py layers
''')

md(r'''
**What the checks say.** 2 and 3: the maps are class-specific and empty on soil, so they are not artefacts. 5: the direction is the same in every sample; the strength of the blur effect varies by plant (seed 48 picked three plants that flip completely, seeds 1 and 2 keep a third to a half of their crop evidence), consistent with Phase I's aggregate 0.86 → 0.21. Two checks change the reading:

- **4, local blur.** Greying the plant out makes it soil, so the crop evidence sits on the plant. But blurring *only* the plant keeps it crop (79 to 100 %), while blurring the *whole image* makes it weed (94 to 100 %). The decision uses the surroundings, not the leaf alone.
- **6, layers.** At the encoder output (stride 16) the crop and weed maps are indistinguishable (about 0.5 with and without blur); at the ASPP output the crop evidence is complete (0.99) and gone under blur (0.08); the decoder only carries it forward. **The crop/weed decision forms in the ASPP**, the module that pools multi-scale context, which is exactly where the surroundings enter.

## 4. Technique 2 — the ASPP output as a feature space

**What.** The same hook mechanism stores `decoder.aspp` (256 channels at stride 16). For every test image, the feature vector of every 16 × 16 cell whose centre pixel is an annotated crop or weed is collected (55 846 cells). Reference: the unblurred cells. Query: the cells of large crops (≥ 5 000 px) after whole-image blur σ 4. Two views: PCA fitted on the reference for the picture, and for the number, the share of weed among each cell's 20 nearest reference cells from *other* images (chance level = the overall weed share, 0.59).

**Why this technique.** Check 6 located the decision in the ASPP; a representation view of that layer tests the same claim without gradients: if blur really moves a crop to "weed" inside the network, its feature vector must move from the crop cloud to the weed cloud. PCA is used because two linear components already separate the classes; nearest neighbours give a number that does not depend on the projection.
''')

code(r'''
%run ../tools/phase2_representation.py
show(P2 / "representation" / "pca_blur.png", width=1100)
display(pd.read_csv(P2 / "representation" / "knn_summary.csv"))
''')

md(r'''
**Reading.** Crop and weed are almost perfectly separated at the ASPP output; the first principal component alone does it. Unblurred crop cells have 5 % weed neighbours, large-crop cells 3 %. The same large-crop cells after blur have 76 % weed neighbours and 78 % of them sit in a weed-majority neighbourhood, matching the 79 % that the classifier calls weed. Small crops sit in between (21 % with a weed majority), the representational side of Phase I's "small crops are called weed".

## 5. Answer

- The crop evidence is on the plant (greying it out gives soil), but the crop-versus-weed **decision is made in the ASPP from the plant and its surroundings**: remove fine detail everywhere and a large crop becomes a weed in the representation and in the output; remove it on the plant alone and it stays crop.
- The two techniques agree: Grad-CAM shows the evidence switching from the crop logit to the weed logit on the same pixels; the feature space shows the same cells moving from the crop cloud to the weed cloud.
- Phase I's "fine leaf texture" is refined to "fine detail of the scene at the scale the ASPP pools". For the sprayer the consequence is unchanged: a defocused or low-resolution camera turns the crop row into weeds.

**Not done, by choice.** No layers beyond the three hooked, no training-trajectory analysis, no second checkpoint, no other perturbations; the small-crop behaviour is reported as it appears in both techniques and not pursued further.

## 6. Software used and why

| Package | Used for | Why |
|---|---|---|
| PyTorch 2.7.1 (CUDA 11.8) | running the model, forward hooks, gradients for Grad-CAM, GPU nearest-neighbour search (`torch.cdist`) | the checkpoint is a PyTorch model; autograd gives Grad-CAM for free; the 55 k × 55 k neighbour search takes seconds on the GPU |
| segmentation-models-pytorch 0.5.0 | the DeepLabV3+ / MobileNetV2 architecture | the exact version the model was trained with; the checkpoint keys must match |
| NumPy 1.26 | arrays, standardisation, PCA by SVD | no further dependency needed for a 2-component PCA |
| OpenCV 4.10 | image I/O, the training-time resize and padding, connected components (plants as objects), Gaussian blur, distance transforms, contours | one library for all image operations; its resize reproduces the training preprocessing to 2.4e-7 |
| pandas 1.5 | tables and CSV outputs | every number in the text comes from a CSV written by a script |
| matplotlib 3.10 | all figures | consistent styling with Phase I |
| Jupyter / nbconvert / nbformat | this notebook, generated by `tools/build_notebook_phase2.py` and executed headlessly | prose and results come from one run; nothing can go stale |

Not used: scikit-learn (its neighbour search crashed on this Windows build and PCA/kNN are a few lines in NumPy/PyTorch), albumentations (the training preprocessing is re-implemented in OpenCV in `scripts/beans_common.py`), any explanation toolbox (Grad-CAM for a single plant is 20 lines with a hook).

```bash
# reproduce everything in this notebook from the repository root (GPU, about 8 minutes)
python tools/phase2_gradcam.py --isolated-small --tag _isolated
python tools/phase2_gradcam_checks.py positive
python tools/phase2_gradcam_checks.py negative
python tools/phase2_gradcam_checks.py occlusion
python tools/phase2_gradcam.py --seed 1 --isolated-small --tag _seed1
python tools/phase2_gradcam.py --seed 2 --isolated-small --tag _seed2
python tools/phase2_gradcam_checks.py layers
python tools/phase2_representation.py
python tools/build_notebook_phase2.py notebooks/AI_Gangsta_phase2.ipynb
```
''')

code(r'''
import torch, cv2, matplotlib, segmentation_models_pytorch as smp
print("python", platform.python_version(), "| torch", torch.__version__, "| smp", smp.__version__, "| numpy", np.__version__,
      "| opencv", cv2.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__,
      "| device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
''')

nb["cells"] = cells
out = sys.argv[1]
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
