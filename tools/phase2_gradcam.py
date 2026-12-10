"""Phase II, technique 1: Grad-CAM on the decoder features for individual plants.

Question (from Phase I): the crop/weed decision rests on fine leaf texture; small crops are called
weed and blur turns large crops into weed. Where does the crop evidence sit, and where is it lost?

Method
  - hook `decoder.block2` (256 channels at stride 4 = 320 x 320 for a 1280 px input), the last
    feature map before the 1x1 classifier (see scripts/README.md, hook table)
  - for one annotated plant: score = sum of the CROP logit over the plant's pixels (network grid)
    (and separately the WEED logit); backpropagate to the hooked features
  - Grad-CAM: weight each channel by its mean gradient, sum, ReLU, upsample, map back to 800 x 1200
  - three groups of plants: large crops detected / the same large crops blurred (sigma 4) /
    small crops that the model calls weed

Outputs (phase2/gradcam/): plants.csv (which plants, scores, CAM-inside-plant share),
gradcam_groups.png (the figure), one npz per plant with the raw maps.

Usage (repository root, GPU recommended, ~1 min):
    python tools/phase2_gradcam.py [--n-per-group 3] [--seed 48]
"""
import argparse, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import beans_common as bc  # noqa: E402

PRED = ROOT / "predictions" / "test"
OUT = ROOT / "phase2" / "gradcam"
HOOK = "decoder.block2"


# ───────────────────────── plant selection (same object logic as the notebook) ─────────────────────────
def list_plants(ids):
    rows = []
    for sid in ids:
        gt = bc.load_mask(bc.mask_path(ROOT, sid)); pr = bc.load_mask(PRED / "masks" / f"{sid}.png")
        n, lab, stats, _ = cv2.connectedComponentsWithStats((gt == 1).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            m = lab == k
            x, y, w, h, area = stats[k]
            y0, y1, x0, x1 = max(0, y - 60), min(800, y + h + 60), max(0, x - 60), min(1200, x + w + 60)
            ctx = gt[y0:y1, x0:x1]; weed_ctx = float((ctx == 2).sum() / max(1, ctx.size - int(m[y0:y1, x0:x1].sum())))
            rows.append({"id": sid, "label": k, "area": int(area), "x": int(x), "y": int(y), "w": int(w), "h": int(h), "weed_ctx": weed_ctx,
                         "frac_crop": float((pr[m] == 1).mean()), "frac_plant": float((pr[m] > 0).mean())})
    df = pd.DataFrame(rows)
    df["status"] = np.where(df.frac_crop >= 0.5, "detected", np.where(df.frac_plant >= 0.5, "swapped", "missed"))
    return df


def pick_groups(df, n, seed, isolated=False):
    rng = np.random.default_rng(seed)
    big = df[(df.area.between(5000, 20000)) & (df.frac_crop >= 0.9)]
    small = df[(df.area.between(200, 1000)) & (df.status == "swapped")]
    if isolated:                      # small crops with little weed around them: separates "small" from "inside a weed patch"
        small = small[small.weed_ctx < 0.10]
    def sample(d):  # one plant per image, fixed seed
        d = d.sample(frac=1, random_state=int(rng.integers(1 << 30))).drop_duplicates("id")
        return d.head(n)
    return sample(big), sample(small)


# ───────────────────────── Grad-CAM ─────────────────────────
class CamModel:
    def __init__(self, device, hook=HOOK, checkpoint=None):
        self.model, _ = bc.load_model(checkpoint or ROOT / "model" / "best.pt", device)
        self.device = device
        self.hook_name = hook
        self.act = None
        dict(self.model.named_modules())[hook].register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        out.retain_grad(); self.act = out

    def run(self, image_rgb, plant_mask):
        """Returns dict with logits (3,H,W), cam_crop, cam_weed (H,W) on the 800x1200 grid, and scores."""
        x, meta = bc.preprocess(image_rgb)
        xt = torch.from_numpy(x[None]).to(self.device)
        m_net = bc.preprocess_mask(plant_mask.astype(np.uint8)) == 1          # plant on the 1280 grid
        m_t = torch.from_numpy(m_net).to(self.device)
        logits = self.model(xt)                                                 # (1, 3, 1280, 1280)
        out = {"meta": meta}
        for name, c in [("crop", 1), ("weed", 2)]:
            self.model.zero_grad(set_to_none=True)
            if self.act.grad is not None: self.act.grad = None
            score = logits[0, c][m_t].mean()                                    # mean class logit over the plant
            score.backward(retain_graph=True)
            g = self.act.grad[0]; a = self.act[0].detach()                      # (256, 320, 320)
            w = g.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((w * a).sum(0)).cpu().numpy()                      # (320, 320) for decoder.block2; coarser for deeper hooks
            cam = cv2.resize(cam, (bc.NETWORK_SIZE, bc.NETWORK_SIZE), interpolation=cv2.INTER_LINEAR)
            out[f"cam_{name}"] = bc.postprocess_logits(cam[None], meta)[0]      # (800, 1200)
            out[f"score_{name}"] = float(score)
        out["logits"] = bc.postprocess_logits(logits[0].detach().cpu().numpy(), meta)
        return out


def gaussian_blur(img, sigma=4.0):
    k = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(img, (k, k), sigma)


# ───────────────────────── figure ─────────────────────────
def crop_window(row, margin=1.0, min_size=160):
    cx, cy = row.x + row.w / 2, row.y + row.h / 2
    half = max(min_size / 2, max(row.w, row.h) * (0.5 + margin / 2))
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half)); x1, y1 = int(min(1200, cx + half)), int(min(800, cy + half))
    return slice(y0, y1), slice(x0, x1)


def heat_overlay(img, cam, win):
    c = cam[win]; c = c / (c.max() + 1e-8)
    heat = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    return cv2.addWeighted(img[win], 0.45, heat, 0.55, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-group", type=int, default=3)
    ap.add_argument("--seed", type=int, default=48)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--isolated-small", action="store_true", help="pick small crops with < 10 %% weed in a 60 px margin around them")
    ap.add_argument("--tag", default="", help="suffix for the output figure and csv")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    ids = bc.read_split(ROOT, "test")
    plants = list_plants(ids)
    big, small = pick_groups(plants, args.n_per_group, args.seed, args.isolated_small)
    sm = plants[(plants.area.between(200, 1000)) & (plants.status == "swapped")]
    print(f"crop objects on test: {len(plants)}; candidates large-detected {int(((plants.area.between(5000,20000))&(plants.frac_crop>=0.9)).sum())}, "
          f"small-swapped {len(sm)}, of which with < 10 % weed around them {int((sm.weed_ctx < 0.10).sum())}")

    cam = CamModel(args.device)
    groups = [("large crop, detected", big, False), ("same large crop, blur σ 4", big, True), ("small crop, called weed", small, False)]
    records, panels = [], []
    for gname, sel, blur in groups:
        for _, row in sel.iterrows():
            img = bc.load_image_rgb(bc.image_path(ROOT, row.id)); gt = bc.load_mask(bc.mask_path(ROOT, row.id))
            n, lab, _, _ = cv2.connectedComponentsWithStats((gt == 1).astype(np.uint8), connectivity=8)
            m = lab == row.label
            inp = gaussian_blur(img) if blur else img
            r = cam.run(inp, m)
            pred = r["logits"].argmax(0).astype(np.uint8)
            win = crop_window(row)
            # local comparison: normalise both maps within the displayed window, then ask on what share of the
            # plant's pixels the crop evidence is stronger than the weed evidence
            cc = r["cam_crop"] / (r["cam_crop"][win].max() + 1e-8); cw = r["cam_weed"] / (r["cam_weed"][win].max() + 1e-8)
            crop_share = float((cc[m] > cw[m]).mean())
            rec = {"group": gname, "id": row.id, "label": int(row.label), "area": int(row.area), "blur": blur, "weed_in_context": float(row.weed_ctx),
                   "pred_crop_frac": float((pred[m] == 1).mean()), "pred_weed_frac": float((pred[m] == 2).mean()),
                   "mean_logit_crop": float(r["logits"][1][m].mean()), "mean_logit_weed": float(r["logits"][2][m].mean()),
                   "crop_evidence_share": crop_share}
            records.append(rec)
            np.savez_compressed(OUT / f"{row.id}_{row.label}_{'blur' if blur else 'orig'}.npz", cam_crop=r["cam_crop"][win].astype(np.float16),
                                cam_weed=r["cam_weed"][win].astype(np.float16), pred=pred[win], gt=gt[win], window=[win[0].start, win[0].stop, win[1].start, win[1].stop])
            contour = inp[win].copy()
            cnts, _ = cv2.findContours(m[win].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(contour, cnts, -1, (255, 255, 255), 2)
            panels.append((gname, row, rec, [contour, bc.overlay(inp[win], pred[win], 0.8), heat_overlay(inp, r["cam_crop"], win), heat_overlay(inp, r["cam_weed"], win)]))
            print(f"  {gname:28s} {row.id} #{row.label:3d} area {row.area:6d}  pred crop {rec['pred_crop_frac']:.2f} weed {rec['pred_weed_frac']:.2f}  "
                  f"logit crop {rec['mean_logit_crop']:6.2f} weed {rec['mean_logit_weed']:6.2f}  crop-evidence share {crop_share:.2f}  weed around {row.weed_ctx:.2f}")
    df = pd.DataFrame(records); df.to_csv(OUT / f"plants{args.tag}.csv", index=False)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = ["input, annotated plant outlined", "prediction (crop green, weed red)", "Grad-CAM for the CROP logit", "Grad-CAM for the WEED logit"]
    fig, axes = plt.subplots(len(panels), 4, figsize=(13, 3.2 * len(panels)))
    for i, (gname, row, rec, ims) in enumerate(panels):
        for j, im in enumerate(ims):
            ax = axes[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            if i == 0: ax.set_title(cols[j], fontsize=10)
        axes[i, 0].set_ylabel(f"{gname}\n{row.id} · {row.area} px · weed around: {row.weed_ctx*100:.0f} %", fontsize=8)
        axes[i, 1].set_xlabel(f"crop {rec['pred_crop_frac']*100:.0f} % · weed {rec['pred_weed_frac']*100:.0f} % of plant pixels", fontsize=8)
        axes[i, 2].set_xlabel(f"mean crop logit {rec['mean_logit_crop']:.1f} · crop evidence beats weed on {rec['crop_evidence_share']*100:.0f} % of the plant", fontsize=8)
        axes[i, 3].set_xlabel(f"mean weed logit {rec['mean_logit_weed']:.1f}", fontsize=8)
    fig.suptitle(f"Grad-CAM at {HOOK} (stride 4) for the crop and weed logits of single annotated plants, test split", x=0.01, ha="left", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.99)); fig.savefig(OUT / f"gradcam_groups{args.tag}.png", dpi=110); print("wrote", OUT / f"gradcam_groups{args.tag}.png")
    pd.set_option("display.width", 200)
    print(df.groupby("group")[["pred_crop_frac", "mean_logit_crop", "mean_logit_weed", "crop_evidence_share", "weed_in_context"]].mean().round(2))


if __name__ == "__main__":
    main()
