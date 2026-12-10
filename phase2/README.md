# Phase II — What did the model learn? One question, two techniques

**Scope.** One active team member, so Phase II is deliberately narrow: one behaviour from Phase I,
two "open the box" techniques on one layer, every claim checked. Everything here runs on the repository
with `model/best.pt` and the 60 test images; the code is `tools/phase2_gradcam.py`,
`tools/phase2_gradcam_checks.py` and `tools/phase2_representation.py`.

## The question, from Phase I

Phase I (notebook section 3.6) found that blurring the input with σ 4 turns crop into weed: crop IoU
falls from 0.86 to 0.21 and 4.4 M crop pixels are predicted as weed, while brightness, contrast and mild
noise change nothing. Phase I read this as "the crop/weed decision rests on fine leaf texture".

Phase II asks: **where inside the network does the crop evidence live, and where is it lost when the
image is blurred?**

## Technique 1 — Grad-CAM on single plants

Hook `decoder.block2` (256 channels, stride 4, the last feature map before the classifier). For one
annotated plant, the score is the mean crop logit over the plant's pixels; its gradient weights the
channels (Grad-CAM). The same is done for the weed logit, so each plant gets a crop map and a weed map.
Three groups: large crops the model detects, the same crops after whole-image blur σ 4, and small crops
the model calls weed. Figure: `gradcam/gradcam_groups_isolated.png` (small crops with no weed nearby);
numbers: `gradcam/plants_isolated.csv`.

| group (3 plants, seed 48) | predicted crop on the plant | mean crop logit | mean weed logit | crop map beats weed map on … of the plant |
|---|---|---|---|---|
| large crop, detected | 96 % | +3.9 | −2.7 | 98 % |
| same crop, image blurred σ 4 | 3 % | −1.5 | +3.8 | 6 % |
| small crop, called weed | 19 % | −0.3 | +1.2 | 18 % |

Reading: on a detected crop the crop map covers the whole leaf area and the weed map is dark. After blur
the crop map collapses to specks and the weed map covers the same leaves. Small crops get no crop
evidence even when no weed is near them (so size is a cue on its own).

**Validation** (`gradcam/VALIDATION_PROTOCOL.md`, all commands and outputs): the maps are class-specific
(weed plants give weed maps, 99 to 100 %), empty on soil, and stable over two further random plant samples
(blur removes between a third and all of the crop evidence depending on the plant). Two checks changed
the reading:

- **Local blur.** Blurring only the plant (surroundings untouched) keeps it crop (79 to 100 %); blurring
  the whole image makes it weed (94 to 100 %). The decision uses the surroundings, not the leaf alone.
- **Layers.** Hooked at the encoder output (stride 16) the crop and weed maps are indistinguishable (crop
  wins on about 0.5 of the plant with and without blur); at the ASPP output the crop evidence is complete
  (0.99) and gone under blur (0.08); the decoder only carries it forward. The decision forms in the ASPP,
  the module that pools multi-scale context.

## Technique 2 — the ASPP output as a feature space

Hook `decoder.aspp` (256 channels, stride 16). For every test image, the feature vector of every 16 × 16
cell whose centre is an annotated plant pixel (55 846 cells: 22 819 crop, 33 027 weed). Reference: the
unblurred cells. Query: the cells of large crops (≥ 5 000 px) after whole-image blur σ 4. PCA for the
picture (`representation/pca_blur.png`), the share of weed among the 20 nearest reference cells from other
images for the number (`representation/knn_summary.csv`; chance level = overall weed share 0.59).

| cells | n | weed share among 20 nearest cells | cells with a weed majority |
|---|---|---|---|
| weed, unblurred | 33 027 | 0.96 | 97 % |
| crop, unblurred | 22 819 | 0.05 | 3 % |
| large crops, unblurred | 14 186 | 0.03 | 1 % |
| **large crops, image blurred σ 4** | 14 186 | **0.76** | **78 %** |
| small crops (< 1 000 px), unblurred | 865 | 0.25 | 21 % |

Reading: crop and weed are almost perfectly separated at the ASPP output (first principal component
alone). Blurring moves the large-crop cells out of the crop cloud and into the weed cloud: 78 % of them
now have a weed majority among their neighbours, matching the 79 % of them the classifier calls weed.
Small crops sit in between (21 % with a weed majority), which is the representational side of Phase I's
"small crops are called weed".

## Answer

- The crop evidence is on the plant (greying it out gives soil), but the crop-versus-weed decision is
  made in the ASPP from the plant **and its surroundings**: remove fine detail everywhere and a large crop
  becomes a weed in the representation and in the output; remove it on the plant alone and it stays crop.
- The two techniques agree: Grad-CAM shows the evidence switching from the crop to the weed logit on the
  same pixels; the feature space shows the same cells moving from the crop to the weed cloud.
- Phase I's statement is refined from "fine leaf texture" to "fine detail of the scene at the scale the
  ASPP pools"; for the sprayer the consequence is unchanged, a defocused or low-resolution camera turns
  the crop row into weeds.

## Not done, by choice

No other layers beyond the three hooked, no training-trajectory analysis, no other checkpoints, no
other perturbations. The small-crop behaviour is reported as it appears in both techniques but was not
pursued further.
