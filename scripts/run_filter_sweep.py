"""Compare the segmentation+tracking pipeline at the OLD (strict) vs NEW (loose)
filter settings.

  OLD : intensity >= 0.30, temporal distance < 20 px
  NEW : intensity >= 0.20, temporal distance < 30 px

Outputs:
  figures/filter_sweep_diagnostic.png
  figures/filter_sweep_overlay.png
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "btrack"))

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import io
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects
from skimage.measure import regionprops, label as sk_label
from scipy.ndimage import label as ndi_label
from scipy.spatial import cKDTree

import btrack
from btrack import datasets
from btrack.utils import segmentation_to_objects

# ---------------------------------------------------------------------- load
print("loading image...")
raw_img = io.imread(str(PROJECT_ROOT / "data" / "Droplet tracking.tif"))
raw_img_2d = np.max(raw_img, axis=1)
q = np.quantile(raw_img_2d, [0.001, 0.999], axis=(1, 2))
img_2d_normalized = np.clip(
    (raw_img_2d - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
    0, 1,
)
n_frames = len(img_2d_normalized)

# ----------------------------------------------------------- segmentation fn
def segment(intensity_thresh: float, temporal_dist: float):
    binary_img_otsu = [f > threshold_otsu(f) for f in img_2d_normalized]
    raw_seg = np.array([
        ndi_label(remove_small_objects(binary_img_otsu[t], min_size=50))[0]
        for t in range(n_frames)
    ])

    prop_seg = np.zeros_like(raw_seg)
    for t in range(n_frames):
        fl = raw_seg[t]
        for r in regionprops(fl, intensity_image=img_2d_normalized[t]):
            if r.mean_intensity >= intensity_thresh and r.solidity >= 0.60:
                prop_seg[t][fl == r.label] = r.label
        prop_seg[t] = sk_label(prop_seg[t] > 0)

    centroids = [
        {r.label: np.array(r.centroid) for r in regionprops(prop_seg[t])}
        for t in range(n_frames)
    ]

    seg_stack = np.zeros_like(prop_seg)
    for t in range(n_frames):
        trees = []
        for dt in [-1, 1]:
            tn = t + dt
            if 0 <= tn < n_frames and len(centroids[tn]) > 0:
                trees.append(cKDTree(np.array(list(centroids[tn].values()))))
            else:
                trees.append(None)
        for lbl, c in centroids[t].items():
            count = 1
            for tree in trees:
                if tree is not None and tree.query(c)[0] < temporal_dist:
                    count += 1
            if count >= 2:
                seg_stack[t][prop_seg[t] == lbl] = lbl
        seg_stack[t] = sk_label(seg_stack[t] > 0)
    return seg_stack

# ------------------------------------------------------------------- track fn
def track(seg_stack):
    objects = segmentation_to_objects(seg_stack, properties=("area",))
    tr = btrack.BayesianTracker()
    tr.configure(datasets.cell_config())
    tr.max_search_radius = 100
    tr.volume = ((0, 1024), (0, 1024))
    tr.append(objects)
    tr.track()
    tr.optimise()
    return tr.tracks, len(objects)

# ---------------------------------------------------------------- run BOTH
print("\n=== OLD: intensity>=0.30, temporal<20px ===")
seg_old = segment(0.30, 20)
tracks_old, n_obj_old = track(seg_old)

print("\n=== NEW: intensity>=0.20, temporal<30px ===")
seg_new = segment(0.20, 30)
tracks_new, n_obj_new = track(seg_new)

# ----------------------------------------------------------- compute stats
def per_frame(seg):
    return np.array([int(seg[t].max()) for t in range(n_frames)])

def stats(label, n_obj, tracks):
    L = [len(t) for t in tracks]
    print(f"  {label:8s}  detections={n_obj:5d}  tracks={len(tracks):4d}  "
          f"median_len={np.median(L):4.1f}  max_len={max(L):3d}  "
          f">10frames={sum(1 for x in L if x > 10):3d}  "
          f">25frames={sum(1 for x in L if x > 25):3d}")
    from collections import Counter
    return Counter(str(t.fate).split('.')[-1] for t in tracks)

n_per_old = per_frame(seg_old)
n_per_new = per_frame(seg_new)

print("\n" + "=" * 78)
print("COMPARISON")
print("=" * 78)
fates_old = stats("OLD",  n_obj_old, tracks_old)
fates_new = stats("NEW",  n_obj_new, tracks_new)
print()
print(f"  OLD fates: {dict(fates_old)}")
print(f"  NEW fates: {dict(fates_new)}")
print(f"\n  detections/frame:  OLD mean={n_per_old.mean():5.1f}  "
      f"NEW mean={n_per_new.mean():5.1f}  "
      f"(+{n_per_new.mean() - n_per_old.mean():.1f}, "
      f"+{100*(n_per_new.mean() - n_per_old.mean())/n_per_old.mean():.0f}%)")
print(f"  peak frame N:      OLD max ={n_per_old.max():5d}  "
      f"NEW max ={n_per_new.max():5d}  "
      f"(+{n_per_new.max() - n_per_old.max()})")

# ---------------------------------------------------------- diagnostic plot
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

ax[0].plot(n_per_old, "o-", label=f"OLD (i>=0.30, d<20px)  mean={n_per_old.mean():.1f}",
           color="tab:gray")
ax[0].plot(n_per_new, "o-", label=f"NEW (i>=0.20, d<30px)  mean={n_per_new.mean():.1f}",
           color="tab:green")
ax[0].set_ylabel("detections / frame")
ax[0].axvspan(35, 36, color="red", alpha=0.10)
ax[0].legend(loc="upper right")
ax[0].grid(True, alpha=0.3)

active_old = np.zeros(n_frames, dtype=int)
active_new = np.zeros(n_frames, dtype=int)
for tr in tracks_old:
    for t in tr.t:
        if 0 <= int(t) < n_frames: active_old[int(t)] += 1
for tr in tracks_new:
    for t in tr.t:
        if 0 <= int(t) < n_frames: active_new[int(t)] += 1

ax[1].plot(active_old, "o-", label=f"OLD active tracks  ({len(tracks_old)} total)",
           color="tab:gray")
ax[1].plot(active_new, "o-", label=f"NEW active tracks  ({len(tracks_new)} total)",
           color="tab:green")
ax[1].set_ylabel("active bTrack tracks")
ax[1].set_xlabel("frame t")
ax[1].axvspan(35, 36, color="red", alpha=0.10)
ax[1].legend(loc="upper right")
ax[1].grid(True, alpha=0.3)

fig.suptitle("Filter sweep: strict (old) vs loose (new) thresholds",
             fontsize=13, fontweight="bold")
fig.tight_layout()
out1 = str(PROJECT_ROOT / "figures" / "filter_sweep_diagnostic.png")
plt.savefig(out1, dpi=120, bbox_inches="tight")
print(f"\nwrote {out1}")

# ---------------------------------------------------------- visual overlay
fig2, axes = plt.subplots(1, 3, figsize=(16, 5.5))
snapshot_t = 11  # peak of Run 1

axes[0].imshow(img_2d_normalized[snapshot_t], cmap="gray", vmin=0, vmax=1)
axes[0].set_title(f"raw (frame {snapshot_t})", fontweight="bold")

axes[1].imshow(img_2d_normalized[snapshot_t], cmap="gray", vmin=0, vmax=1)
mask_old = seg_old[snapshot_t] > 0
axes[1].contour(mask_old, levels=[0.5], colors="tab:cyan", linewidths=0.6)
n_old_t = int(seg_old[snapshot_t].max())
axes[1].set_title(f"OLD seg  ({n_old_t} detections)", fontweight="bold")

axes[2].imshow(img_2d_normalized[snapshot_t], cmap="gray", vmin=0, vmax=1)
mask_new = seg_new[snapshot_t] > 0
axes[2].contour(mask_new, levels=[0.5], colors="tab:orange", linewidths=0.6)
n_new_t = int(seg_new[snapshot_t].max())
axes[2].set_title(f"NEW seg  ({n_new_t} detections)", fontweight="bold")

for ax_ in axes:
    ax_.set_xticks([]); ax_.set_yticks([])

fig2.suptitle(f"Segmentation overlay at frame {snapshot_t} (Run 1 peak)",
              fontsize=13, fontweight="bold")
fig2.tight_layout()
out2 = str(PROJECT_ROOT / "figures" / "filter_sweep_overlay.png")
plt.savefig(out2, dpi=120, bbox_inches="tight")
print(f"wrote {out2}")
