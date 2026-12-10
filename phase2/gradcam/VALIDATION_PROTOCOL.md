# Phase II, technique 1 (Grad-CAM): validation protocol

Date: 05.12.2026 · Model: `model/best.pt` (epoch 89) · Data: test split (60 images) · Hook: `decoder.block2`
unless stated otherwise · Environment: conda `ait_env` (torch 2.7.1 + CUDA 11.8, segmentation-models-pytorch 0.5.0).
`yolo_env` lacks `segmentation_models_pytorch`; activate `ait_env` or install the package there.

Every command below is run from the repository root. Outputs are reproduced verbatim; the CSVs and
figures named under each check are the evidence to re-inspect.

| # | Check | Verdict |
|---|---|---|
| 1 | Hook sanity | pass |
| 2 | Positive control (weed plants, weed logit) | pass |
| 3 | Negative control (soil boxes, crop logit) | pass |
| 4 | Occlusion / local blur (gradient-free) | pass, with an important refinement of the Phase I reading |
| 5 | Seed stability (two further plant samples) | pass |
| 6 | Other layers (where the cue is lost) | pass, informative |

---

## 1. Hook sanity

Purpose: the hooked layer must be the last feature map before the classifier, with the expected shape.

```
python scripts/inspect_model.py --depth 3
```

```
module                          type                         params  output shape (N,C,H,W)
encoder.features.13             InvertedResidual            118,272  (1, 96, 80, 80)
decoder.aspp                    Sequential                2,072,064  (1, 256, 80, 80)
decoder.block2                  Sequential                   81,072  (1, 256, 320, 320)
decoder.block2.0                SeparableConv2d              80,560  (1, 256, 320, 320)
decoder.block2.1                BatchNorm2d                     512  (1, 256, 320, 320)
decoder.block2.2                ReLU                              0  (1, 256, 320, 320)
```

Verdict: `decoder.block2` outputs 256 × 320 × 320 (stride 4 of the 1280 input), as assumed in the script.
`segmentation_head` follows it directly. Pass.

## 2. Positive control: large annotated weeds scored with the weed logit

Purpose: the method must find weed evidence on weed plants the way it finds crop evidence on crop plants.
Three large weeds (5 k to 20 k px, at least 90 % predicted weed), one per image, seed 48. 76 candidates existed.

```
python tools/phase2_gradcam_checks.py positive
```

```
large weeds (5k-20k px, >=90 % predicted weed) available: 76
  rose2_haricot_0232 #20 area 9190: logit crop -5.08 weed 4.71, weed evidence beats crop on 100 % of the plant
  rose3_haricot_0152 #97 area 6400: logit crop -5.10 weed 4.99, weed evidence beats crop on 100 % of the plant
  rose2_haricot_0288 #31 area 7227: logit crop -4.20 weed 3.83, weed evidence beats crop on 99 % of the plant
```

Files: `checks/positive_control.csv`, `checks/positive_control.png`. In the figure the weed map covers the
weed plant and is dark on neighbouring crops; the crop map does the opposite.
Verdict: pass. The maps are class-specific, not "any plant" maps.

## 3. Negative control: soil boxes scored with the crop logit

Purpose: scoring a region with no plant must give weak, unstructured maps and soil logits.
Box centred on the soil point farthest from any annotated plant in three images (side up to 100 px, kept
inside the image; the box is shifted inwards when that point lies on the border, which is why the distance
to the nearest plant is smaller in two cases).

```
python tools/phase2_gradcam_checks.py negative
```

```
  rose2_haricot_0012 soil box 100x100 at (0,587), >= 70 px from any plant: logits soil 7.73 crop -10.48 weed -3.82; crop-CAM max inside box = 0 % of the image maximum
  rose2_haricot_0092 soil box 100x100 at (1100,31), >= 22 px from any plant: logits soil 6.78 crop -10.93 weed -1.32; crop-CAM max inside box = 0 % of the image maximum
  rose3_haricot_0266 soil box 80x80 at (392,720), >= 0 px from any plant: logits soil 6.22 crop -9.86 weed -2.09; crop-CAM max inside box = 0 % of the image maximum
```

An earlier run with a stricter box (every pixel at least 40 px from a plant, rose2_haricot_0012 at (885,547))
gave the same result: soil 8.45, crop −6.67, weed −7.61, crop-CAM max in box 0 % of the image maximum.
Files: `checks/negative_control.csv`, `checks/negative_control.png`.
Verdict: pass. On soil the crop map is empty; the maps in check 2 and in the main figure are not artefacts of
the normalisation.

## 4. Occlusion and local blur (no gradients involved)

Purpose: confirm with input manipulation alone that (a) the crop evidence lives on the plant's pixels, and
(b) test whether the blur effect of Phase I is caused by the plant's own texture or by its surroundings.
Three large crops (seed 48). (a) plant pixels plus a 5 px margin replaced by the image's median soil colour;
(b) only the plant (plus 5 px, feathered) blurred with σ 4, surroundings untouched.

```
python tools/phase2_gradcam_checks.py occlusion
```

```
  rose2_haricot_0012 #27: original crop 0.98 | plant greyed -> soil 1.00 crop 0.00 | plant blurred only -> crop 0.87 weed 0.12 (logit crop 3.6 -> 2.4)
  rose2_haricot_0092 #20: original crop 0.98 | plant greyed -> soil 1.00 crop 0.00 | plant blurred only -> crop 1.00 weed 0.00 (logit crop 3.9 -> 4.6)
  rose3_haricot_0266 #18: original crop 0.92 | plant greyed -> soil 1.00 crop 0.00 | plant blurred only -> crop 0.79 weed 0.20 (logit crop 4.2 -> 3.3)
```

Compare with the same three plants under whole-image blur σ 4 (main figure, `plants.csv`): crop 0.02 / 0.06 / 0.00,
weed 0.97 / 0.94 / 1.00.

Files: `checks/occlusion.csv`, `checks/occlusion.png`.
Verdict: (a) pass: greyed plants become soil, so the crop evidence is on the plant, not around it.
(b) **Refinement of the Phase I reading.** Blurring only the plant keeps it crop (79 to 100 %); blurring the
whole image turns it into weed (94 to 100 %). The swap under blur is therefore not caused by the loss of the
plant's own leaf texture alone. The model compares the plant with its surroundings: when the whole scene loses
fine detail, the plant is read as weed. Phase I's "texture decides crop vs weed" should be stated as "fine detail
of plant *and* surroundings decides crop vs weed; the decision uses context, not only the leaf". This matches
check 6, where the decision forms in the multi-scale context module (ASPP).

## 5. Seed stability

Purpose: the three-plant groups must not be a lucky sample. Rerun with seeds 1 and 2, small crops restricted
to those with < 10 % weed in a 60 px margin (14 of 51 swapped small crops qualify; 233 large detected crops).

```
python tools/phase2_gradcam.py --seed 1 --isolated-small --tag _seed1
python tools/phase2_gradcam.py --seed 2 --isolated-small --tag _seed2
```

Crop-evidence share (share of the plant's pixels where the crop map beats the weed map), per group, mean of 3 plants:

| group | seed 48 | seed 1 | seed 2 |
|---|---|---|---|
| large crop, detected | 0.98 | 0.98 | 1.00 |
| same large crop, blur σ 4 | 0.06 | 0.37 | 0.33 |
| small crop, called weed (isolated) | 0.18 | 0.01 | 0.00 |

Predicted crop share on the plant, blurred large crops: seed 48: 0.02 / 0.06 / 0.00; seed 1: 0.23 / 0.35 / 0.54;
seed 2: 0.47 / 0.15 / 0.37. Small isolated crops: crop evidence 0.00 in 8 of 9 plants across the three seeds
(the exception, rose2_haricot_0186 #14 in seed 48, is a borderline plant predicted 46 % crop).

Files: `plants_seed1.csv`, `plants_seed2.csv`, `gradcam_groups_seed1.png`, `gradcam_groups_seed2.png`.
Verdict: pass. The direction is the same in every sample; the strength of the blur effect varies by plant
(seed 48 happened to pick three plants that flip completely), which is consistent with Phase I's aggregate
(crop IoU 0.86 → 0.21 under blur, not 0.00). Report the range, not the seed-48 numbers alone.

## 6. Other layers: where is the crop evidence lost?

Purpose: Phase II asks where the texture/context cue lives. Same three large crops (seed 48), with and without
whole-image blur, hooked at three depths.

```
python tools/phase2_gradcam_checks.py layers
```

```
  encoder.features.13    features (96, 80, 80)
  decoder.aspp           features (256, 80, 80)
  decoder.block2         features (256, 320, 320)
blur                 False  True
hook
decoder.aspp          0.99   0.08
decoder.block2        0.98   0.06
encoder.features.13   0.55   0.52
```

Files: `checks/layers.csv`.
Verdict: at the encoder's stride-16 output the crop-versus-weed maps are indistinguishable (about 0.5 with
and without blur, i.e. no class preference), at the ASPP output the crop evidence is fully present (0.99) and
fully lost under blur (0.08), and the decoder only carries that result forward. The crop/weed decision is
made in the ASPP, the module that pools multi-scale context (atrous rates 12 / 24 / 36 plus image-level
pooling). This is the mechanistic counterpart of check 4: the decision needs the surroundings, and the ASPP
is where the surroundings enter. Caveat: Grad-CAM on a mid-encoder layer is less reliable because those
features are not class-specific; the encoder row says "no separable evidence there", not "no information".

---

## What the checks change in the Phase II story

- Technique 1 is validated: class-specific maps (2), nothing on soil (3), evidence on the plant (4a), stable
  direction across samples (5).
- The Phase I sentence "fine leaf texture decides crop vs weed" is too narrow. Checks 4b and 6 together say:
  the decision is made in the multi-scale context module and needs fine detail in the plant *and* its
  surroundings; remove it everywhere and the plant becomes weed, remove it on the plant alone and it stays crop.
- Small crops called weed get no crop evidence even when isolated from weeds (5), so size is a cue on its own;
  the context result above suggests the model judges size relative to the surrounding scale, which is the
  question for technique 2 (representation analysis on the ASPP output rather than `decoder.block2`).

## Files produced

```
phase2/gradcam/
  gradcam_groups.png, plants.csv                 seed 48, small crops unrestricted (all inside weed patches)
  gradcam_groups_isolated.png, plants_isolated.csv   seed 48, small crops with < 10 % weed around (use this one)
  gradcam_groups_seed1.png, plants_seed1.csv, gradcam_groups_seed2.png, plants_seed2.csv
  <image>_<label>_<orig|blur>.npz               raw crop/weed maps per plant (window coordinates inside)
  checks/positive_control.{png,csv}, negative_control.{png,csv}, occlusion.{png,csv}, layers.csv
  VALIDATION_PROTOCOL.md                        this file
```
