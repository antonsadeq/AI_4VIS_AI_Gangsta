"""Validation checks for the Phase II Grad-CAM analysis (tools/phase2_gradcam.py).

Each check prints its result and writes a figure / CSV under phase2/gradcam/checks/. The protocol
phase2/gradcam/VALIDATION_PROTOCOL.md records commands, outputs and verdicts.

    python tools/phase2_gradcam_checks.py positive     # weed plants with the WEED logit
    python tools/phase2_gradcam_checks.py negative     # soil patches with the CROP logit
    python tools/phase2_gradcam_checks.py occlusion    # grey out the plant / blur only the plant
    python tools/phase2_gradcam_checks.py layers       # same plants, hooks at the encoder and the ASPP
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tools"))
import beans_common as bc                      # noqa: E402
import phase2_gradcam as g                     # noqa: E402

OUT = ROOT / "phase2" / "gradcam" / "checks"; OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda"
SEED = 48


def plant_mask(sid, cls, label):
    gt = bc.load_mask(bc.mask_path(ROOT, sid))
    _, lab, _, _ = cv2.connectedComponentsWithStats((gt == cls).astype(np.uint8), connectivity=8)
    return gt, lab == label


def evidence_share(r, m, win, a="cam_crop", b="cam_weed"):
    ca = r[a] / (r[a][win].max() + 1e-8); cb = r[b] / (r[b][win].max() + 1e-8)
    return float((ca[m] > cb[m]).mean())


def list_objects(cls):
    rows = []
    for sid in bc.read_split(ROOT, "test"):
        gt = bc.load_mask(bc.mask_path(ROOT, sid)); pr = bc.load_mask(g.PRED / "masks" / f"{sid}.png")
        n, lab, stats, _ = cv2.connectedComponentsWithStats((gt == cls).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            m = lab == k; x, y, w, h, area = stats[k]
            rows.append({"id": sid, "label": k, "area": int(area), "x": int(x), "y": int(y), "w": int(w), "h": int(h),
                         "frac_same": float((pr[m] == cls).mean())})
    return pd.DataFrame(rows)


def large_crops(n=3):
    df = g.list_plants(bc.read_split(ROOT, "test"))
    return g.pick_groups(df, n, SEED)[0]


# ───────────────────────── check 2: positive control ─────────────────────────
def positive():
    cam = g.CamModel(DEVICE)
    weeds = list_objects(2)
    sel = weeds[(weeds.area.between(5000, 20000)) & (weeds.frac_same >= 0.9)].sample(frac=1, random_state=SEED).drop_duplicates("id").head(3)
    print(f"large weeds (5k-20k px, >=90 % predicted weed) available: {int(((weeds.area.between(5000,20000))&(weeds.frac_same>=0.9)).sum())}")
    rows, panels = [], []
    for _, row in sel.iterrows():
        img = bc.load_image_rgb(bc.image_path(ROOT, row.id)); gt, m = plant_mask(row.id, 2, row.label)
        r = cam.run(img, m); win = g.crop_window(row)
        weed_share = evidence_share(r, m, win, "cam_weed", "cam_crop")
        rows.append({"id": row.id, "label": int(row.label), "area": int(row.area), "mean_logit_crop": float(r["logits"][1][m].mean()),
                     "mean_logit_weed": float(r["logits"][2][m].mean()), "weed_evidence_share": weed_share})
        panels.append((row, [img[win], bc.overlay(img[win], r["logits"].argmax(0).astype(np.uint8)[win], 0.8),
                             g.heat_overlay(img, r["cam_crop"], win), g.heat_overlay(img, r["cam_weed"], win)], weed_share))
        print(f"  {row.id} #{row.label} area {row.area}: logit crop {rows[-1]['mean_logit_crop']:.2f} weed {rows[-1]['mean_logit_weed']:.2f}, weed evidence beats crop on {weed_share*100:.0f} % of the plant")
    pd.DataFrame(rows).to_csv(OUT / "positive_control.csv", index=False)
    _figure(panels, "Positive control: large annotated WEEDS, same four panels", OUT / "positive_control.png",
            lambda row, s: f"weed plant {row.id} · {row.area} px\nweed evidence beats crop on {s*100:.0f} %")


# ───────────────────────── check 3: negative control ─────────────────────────
def negative():
    cam = g.CamModel(DEVICE)
    rows, panels = [], []
    for sid in ["rose2_haricot_0012", "rose2_haricot_0092", "rose3_haricot_0266"]:
        img = bc.load_image_rgb(bc.image_path(ROOT, sid)); gt = bc.load_mask(bc.mask_path(ROOT, sid))
        dist = cv2.distanceTransform((gt == 0).astype(np.uint8), cv2.DIST_L2, 3)
        # soil box centred on the point farthest from any annotated plant; side = up to 100 px, always >= 30 px away from plants
        y, x = np.unravel_index(int(dist.argmax()), dist.shape); half = int(min(50, max(10, dist[y, x] - 30)))
        y, x = int(np.clip(y, half, gt.shape[0] - half)), int(np.clip(x, half, gt.shape[1] - half))   # keep the box inside the image
        m = np.zeros_like(gt, bool); m[y - half:y + half, x - half:x + half] = True
        r = cam.run(img, m)
        row = pd.Series({"id": sid, "x": x - half, "y": y - half, "w": 2 * half, "h": 2 * half})
        win = g.crop_window(row, margin=1.5)
        cam_in = float(r["cam_crop"][m].max() / (r["cam_crop"].max() + 1e-8))
        rows.append({"id": sid, "box_x": x - half, "box_y": y - half, "box_side": 2 * half, "min_dist_to_plant_px": float(dist[m].min()),
                     "mean_logit_soil": float(r["logits"][0][m].mean()), "mean_logit_crop": float(r["logits"][1][m].mean()),
                     "mean_logit_weed": float(r["logits"][2][m].mean()), "cam_crop_max_in_box_rel_to_image_max": cam_in,
                     "pred_soil_frac": float((r["logits"].argmax(0)[m] == 0).mean())})
        box = img[win].copy(); cv2.rectangle(box, (x - half - win[1].start, y - half - win[0].start), (x + half - win[1].start, y + half - win[0].start), (255, 255, 255), 2)
        panels.append((row, [box, bc.overlay(img[win], r["logits"].argmax(0).astype(np.uint8)[win], 0.8), g.heat_overlay(img, r["cam_crop"], win), g.heat_overlay(img, r["cam_weed"], win)], cam_in))
        print(f"  {sid} soil box {2*half}x{2*half} at ({x-half},{y-half}), >= {dist[m].min():.0f} px from any plant: logits soil {rows[-1]['mean_logit_soil']:.2f} "
              f"crop {rows[-1]['mean_logit_crop']:.2f} weed {rows[-1]['mean_logit_weed']:.2f}; crop-CAM max inside box = {cam_in*100:.0f} % of the image maximum")
    pd.DataFrame(rows).to_csv(OUT / "negative_control.csv", index=False)
    _figure(panels, "Negative control: 100 x 100 px soil boxes scored with the CROP logit (maps normalised to the whole window)", OUT / "negative_control.png",
            lambda row, s: f"soil box {row.id}\ncrop-CAM max in box: {s*100:.0f} % of image max", normalise_window=False)


# ───────────────────────── check 4: occlusion and local blur ─────────────────────────
def occlusion():
    cam = g.CamModel(DEVICE)
    rows, panels = [], []
    for _, row in large_crops().iterrows():
        img = bc.load_image_rgb(bc.image_path(ROOT, row.id)); gt, m = plant_mask(row.id, 1, row.label)
        md = cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        soil_col = np.median(img[gt == 0], axis=0).astype(np.uint8)
        grey = img.copy(); grey[md] = soil_col                                         # (a) plant replaced by median soil colour
        blurred = g.gaussian_blur(img, 4.0)
        feather = cv2.GaussianBlur(md.astype(np.float32), (0, 0), 3)[..., None]
        local = (blurred * feather + img * (1 - feather)).astype(np.uint8)            # (b) only the plant (+5 px) blurred
        win = g.crop_window(row); rec = {"id": row.id, "label": int(row.label), "area": int(row.area)}; ims = []
        for name, im in [("original", img), ("plant_greyed", grey), ("plant_blurred_only", local)]:
            r = cam.run(im, m); pred = r["logits"].argmax(0)
            rec.update({f"{name}_logit_crop": float(r["logits"][1][m].mean()), f"{name}_logit_weed": float(r["logits"][2][m].mean()),
                        f"{name}_pred_crop": float((pred[m] == 1).mean()), f"{name}_pred_weed": float((pred[m] == 2).mean()), f"{name}_pred_soil": float((pred[m] == 0).mean())})
            ims += [im[win], bc.overlay(im[win], pred.astype(np.uint8)[win], 0.8)]
        rows.append(rec); panels.append((row, ims, rec))
        print(f"  {row.id} #{row.label}: original crop {rec['original_pred_crop']:.2f} | plant greyed -> soil {rec['plant_greyed_pred_soil']:.2f} crop {rec['plant_greyed_pred_crop']:.2f} "
              f"| plant blurred only -> crop {rec['plant_blurred_only_pred_crop']:.2f} weed {rec['plant_blurred_only_pred_weed']:.2f} "
              f"(logit crop {rec['original_logit_crop']:.1f} -> {rec['plant_blurred_only_logit_crop']:.1f})")
    pd.DataFrame(rows).to_csv(OUT / "occlusion.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(panels), 6, figsize=(18, 3.2 * len(panels)))
    titles = ["original", "prediction", "plant greyed out", "prediction", "only the plant blurred (σ 4)", "prediction"]
    for i, (row, ims, rec) in enumerate(panels):
        for j, im in enumerate(ims):
            axes[i, j].imshow(im); axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0: axes[i, j].set_title(titles[j], fontsize=10)
        axes[i, 0].set_ylabel(f"{row.id} · {row.area} px", fontsize=8)
        axes[i, 1].set_xlabel(f"crop {rec['original_pred_crop']*100:.0f} %", fontsize=8)
        axes[i, 3].set_xlabel(f"soil {rec['plant_greyed_pred_soil']*100:.0f} % · crop {rec['plant_greyed_pred_crop']*100:.0f} %", fontsize=8)
        axes[i, 5].set_xlabel(f"crop {rec['plant_blurred_only_pred_crop']*100:.0f} % · weed {rec['plant_blurred_only_pred_weed']*100:.0f} %", fontsize=8)
    fig.suptitle("Occlusion and local-blur check (no gradients involved): what happens to the plant's own pixels", x=0.01, ha="left", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(OUT / "occlusion.png", dpi=110); print("wrote", OUT / "occlusion.png")


# ───────────────────────── check 6: other layers ─────────────────────────
def layers():
    rows = []
    sel = large_crops()
    for hook in ["encoder.features.13", "decoder.aspp", "decoder.block2"]:
        cam = g.CamModel(DEVICE, hook=hook)
        shape = None
        for _, row in sel.iterrows():
            img = bc.load_image_rgb(bc.image_path(ROOT, row.id)); gt, m = plant_mask(row.id, 1, row.label); win = g.crop_window(row)
            for blur in [False, True]:
                r = cam.run(g.gaussian_blur(img) if blur else img, m)
                shape = tuple(cam.act.shape[1:])
                rows.append({"hook": hook, "feature_shape": str(shape), "id": row.id, "label": int(row.label), "blur": blur,
                             "crop_evidence_share": evidence_share(r, m, win), "mean_logit_crop": float(r["logits"][1][m].mean())})
        print(f"  {hook:22s} features {shape}")
    df = pd.DataFrame(rows); df.to_csv(OUT / "layers.csv", index=False)
    summary = df.groupby(["hook", "blur"]).crop_evidence_share.mean().unstack().round(2)
    print(summary)


# ───────────────────────── helpers ─────────────────────────
def _figure(panels, title, path, label_fn, normalise_window=True):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = ["input", "prediction", "Grad-CAM crop logit", "Grad-CAM weed logit"]
    fig, axes = plt.subplots(len(panels), 4, figsize=(13, 3.2 * len(panels)))
    for i, (row, ims, s) in enumerate(panels):
        for j, im in enumerate(ims):
            axes[i, j].imshow(im); axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0: axes[i, j].set_title(cols[j], fontsize=10)
        axes[i, 0].set_ylabel(label_fn(row, s), fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(path, dpi=110); print("wrote", path)


if __name__ == "__main__":
    {"positive": positive, "negative": negative, "occlusion": occlusion, "layers": layers}[sys.argv[1]]()
