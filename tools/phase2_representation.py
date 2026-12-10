"""Phase II, technique 2: where do blurred crops land in the ASPP representation?

Technique 1 (Grad-CAM) showed that the crop/weed decision forms in `decoder.aspp` and that whole-image
blur (sigma 4) removes the crop evidence. Here the same layer is looked at as a feature space:
  - hook `decoder.aspp` (256 channels at stride 16); for every test image take the feature vector of
    every 16 x 16 cell whose centre pixel is an annotated crop or weed
  - reference cloud: all plant cells of the unblurred test images
  - query: the cells of large crops (>= 5 000 px) after blurring the whole image with sigma 4
  - picture: PCA fitted on the reference; number: share of weed among the 20 nearest reference cells
    from other images (chance level = overall weed share)

Outputs (phase2/representation/): cells.csv, knn_summary.csv, pca_blur.png

Usage (repository root, GPU, about 1 minute):
    python tools/phase2_representation.py
"""
import argparse, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tools"))
import beans_common as bc                 # noqa: E402
from phase2_gradcam import gaussian_blur  # noqa: E402

OUT = ROOT / "phase2" / "representation"; OUT.mkdir(parents=True, exist_ok=True)
C = {"crop": "#eb6834", "weed": "#1baf7a", "blur": "#7a1f0a", "ink2": "#52514e", "grid": "#e4e3df"}
LARGE = 5000


class FeatureModel:
    def __init__(self, hook, checkpoint, device):
        self.model, _ = bc.load_model(checkpoint, device); self.device = device; self.feat = None
        dict(self.model.named_modules())[hook].register_forward_hook(lambda m, i, o: setattr(self, "feat", o.detach()))

    @torch.no_grad()
    def __call__(self, image_rgb):
        x, _ = bc.preprocess(image_rgb)
        logits = self.model(torch.from_numpy(x[None]).to(self.device))
        return self.feat[0].cpu().numpy(), logits[0].cpu().numpy()


def cells_of_image(sid, img_idx, feat, logits):
    """One row per feature cell whose centre is an annotated plant pixel, with the annotated object's size."""
    gt = bc.load_mask(bc.mask_path(ROOT, sid))
    area = np.zeros(gt.shape, np.int32)
    for c in (1, 2):
        n, l, stats, _ = cv2.connectedComponentsWithStats((gt == c).astype(np.uint8), connectivity=8)
        for k in range(1, n): area[l == k] = stats[k, cv2.CC_STAT_AREA]
    stride = bc.NETWORK_SIZE // feat.shape[1]
    gt_net = bc.preprocess_mask(gt)
    h, w = gt.shape; new_h, new_w, top, left = bc._resize_geometry(h, w, bc.NETWORK_SIZE)
    area_net = np.zeros((bc.NETWORK_SIZE, bc.NETWORK_SIZE), np.int32)
    area_net[top:top + new_h, left:left + new_w] = cv2.resize(area.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    cen = np.arange(stride // 2, bc.NETWORK_SIZE, stride)
    g = gt_net[np.ix_(cen, cen)]; a = area_net[np.ix_(cen, cen)]; pred = logits.argmax(0)[np.ix_(cen, cen)]
    ys, xs = np.where((g == 1) | (g == 2))
    rows = [{"id": sid, "img": img_idx, "cy": int(y), "cx": int(x), "cls": "crop" if g[y, x] == 1 else "weed", "area": int(a[y, x]), "pred": int(pred[y, x])}
            for y, x in zip(ys, xs)]
    return rows, feat[:, ys, xs].T.astype(np.float32)


def extract(fm, ids, blur, tag):
    rows, feats = [], []
    for i, sid in enumerate(ids):
        img = bc.load_image_rgb(bc.image_path(ROOT, sid))
        f, lg = fm(gaussian_blur(img) if blur else img)
        r, x = cells_of_image(sid, i, f, lg); rows += r; feats.append(x)
    df = pd.DataFrame(rows); df["blur"] = tag
    print(f"  {tag}: {len(df)} plant cells from {len(ids)} images")
    return df, np.concatenate(feats)


@torch.no_grad()
def knn_weed_share(ref_img, ref_weed, Zr, qry_img, Zq, k, device, exclude_self=False):
    """Share of weed among the k nearest reference cells that come from a different image (GPU, chunked)."""
    Zr_t = torch.from_numpy(Zr).to(device); ref_img_t = torch.from_numpy(ref_img).to(device); ref_weed_t = torch.from_numpy(ref_weed.astype(np.float32)).to(device)
    out = np.empty(len(Zq), np.float32)
    for s in range(0, len(Zq), 2048):
        q = torch.from_numpy(Zq[s:s + 2048]).to(device); qi = torch.from_numpy(qry_img[s:s + 2048]).to(device)
        d = torch.cdist(q, Zr_t)
        d[qi[:, None] == ref_img_t[None, :]] = float("inf")           # neighbours must come from other images
        idx = d.topk(k, largest=False).indices
        out[s:s + 2048] = ref_weed_t[idx].mean(1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hook", default="decoder.aspp"); ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    ids = bc.read_split(ROOT, "test")
    fm = FeatureModel(args.hook, ROOT / "model" / "best.pt", args.device)
    df0, X0 = extract(fm, ids, False, "unblurred"); dfb, Xb = extract(fm, ids, True, "blurred")

    # standardise on the reference; PCA by SVD (no sklearn: its neighbour search crashes on this Windows build)
    mu, sd = X0.mean(0), X0.std(0) + 1e-6; Z0 = (X0 - mu) / sd; Zb = (Xb - mu) / sd
    U, S, Vt = np.linalg.svd(Z0 - Z0.mean(0), full_matrices=False); ev = S ** 2 / (S ** 2).sum() * 100
    P0 = (Z0 - Z0.mean(0)) @ Vt[:2].T; Pb = (Zb - Z0.mean(0)) @ Vt[:2].T

    ref_img = df0.img.values.astype(np.int64); ref_weed = (df0.cls.values == "weed")
    df0["weed_nn"] = knn_weed_share(ref_img, ref_weed, Z0, ref_img, Z0, args.k, args.device)
    dfb["weed_nn"] = knn_weed_share(ref_img, ref_weed, Z0, dfb.img.values.astype(np.int64), Zb, args.k, args.device)
    cells = pd.concat([df0, dfb], ignore_index=True); cells.to_csv(OUT / "cells.csv", index=False)

    chance = float(ref_weed.mean())
    groups = [("weed cells, unblurred", df0[df0.cls == "weed"]),
              ("crop cells, unblurred", df0[df0.cls == "crop"]),
              (f"crop cells of large crops (>= {LARGE} px), unblurred", df0[(df0.cls == "crop") & (df0.area >= LARGE)]),
              (f"crop cells of large crops (>= {LARGE} px), image blurred σ 4", dfb[(dfb.cls == "crop") & (dfb.area >= LARGE)]),
              ("crop cells of small crops (< 1000 px), unblurred", df0[(df0.cls == "crop") & (df0.area < 1000)])]
    summ = pd.DataFrame([{"group": g, "n_cells": len(d), "weed_share_among_neighbours_mean": d.weed_nn.mean(), "median": d.weed_nn.median(),
                          "share_of_cells_with_weed_majority": float((d.weed_nn > 0.5).mean()), "predicted_weed_share": float((d.pred == 2).mean())} for g, d in groups]).round(3)
    summ["chance_level"] = round(chance, 3); summ.to_csv(OUT / "knn_summary.csv", index=False)
    pd.set_option("display.width", 220); print(summ.to_string(index=False))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    def sub(mask, n=2500):
        idx = np.where(mask)[0]; return rng.choice(idx, min(n, len(idx)), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
    for ax in axes:
        for cls in ["weed", "crop"]:
            s = sub(df0.cls.values == cls); ax.scatter(P0[s, 0], P0[s, 1], s=4, color=C[cls], alpha=0.35, label=f"{cls} cells, unblurred (n = {int((df0.cls == cls).sum()):,})")
        ax.grid(True, color=C["grid"], lw=0.6); ax.set_xlabel(f"PC 1 ({ev[0]:.0f} % of variance)")
    axes[0].set_ylabel(f"PC 2 ({ev[1]:.0f} %)"); axes[0].set_title("reference: annotated plant cells of the 60 test images", loc="left", fontsize=10)
    big_b = (dfb.cls.values == "crop") & (dfb.area.values >= LARGE); s = sub(big_b)
    axes[1].scatter(Pb[s, 0], Pb[s, 1], s=7, color=C["blur"], alpha=0.7, marker="^", label=f"large-crop cells after blur σ 4 (n = {int(big_b.sum()):,})")
    axes[1].set_title("the same large crops after blurring the whole image", loc="left", fontsize=10)
    for ax in axes: ax.legend(loc="upper right", fontsize=8, markerscale=3)
    fig.suptitle(f"PCA of the {args.hook} representation (256-d, standardised): blurring moves crop cells into the weed cloud", x=0.01, ha="left", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "pca_blur.png", dpi=110); print("wrote", OUT / "pca_blur.png")


if __name__ == "__main__":
    main()
