"""Standalone diagnostic: re-runs the segmentation + tracking pipeline from
segmentation.ipynb and produces the frame-dropoff diagnostic plot.

Saves: figures/diagnostic_frame_dropoff.png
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

print("[1/4] Loading and normalizing image...")
raw_img = io.imread(str(PROJECT_ROOT / "data" / "Droplet tracking.tif"))
raw_img_2d = np.max(raw_img, axis=1)
q = np.quantile(raw_img_2d, [0.001, 0.999], axis=(1, 2))
img_2d_normalized = np.clip(
    (raw_img_2d - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
    0, 1,
)
n_frames = len(img_2d_normalized)
print(f"     -> {raw_img.shape} -> normalized {img_2d_normalized.shape}")

print("[2/4] Running 3-pass segmentation...")
binary_img_otsu = [f > threshold_otsu(f) for f in img_2d_normalized]
raw_seg = np.array([
    ndi_label(remove_small_objects(binary_img_otsu[t], min_size=50))[0]
    for t in range(n_frames)
])

prop_seg = np.zeros_like(raw_seg)
for t in range(n_frames):
    fl = raw_seg[t]
    for r in regionprops(fl, intensity_image=img_2d_normalized[t]):
        if r.mean_intensity >= 0.30 and r.solidity >= 0.60:
            prop_seg[t][fl == r.label] = r.label
    prop_seg[t] = sk_label(prop_seg[t] > 0)

centroids = []
for t in range(n_frames):
    centroids.append({r.label: np.array(r.centroid) for r in regionprops(prop_seg[t])})

segmentation_stack = np.zeros_like(prop_seg)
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
            if tree is not None and tree.query(c)[0] < 20:
                count += 1
        if count >= 2:
            segmentation_stack[t][prop_seg[t] == lbl] = lbl
    segmentation_stack[t] = sk_label(segmentation_stack[t] > 0)

print(f"     -> {sum(segmentation_stack[t].max() for t in range(n_frames))} total detections")

print("[3/4] Running bTrack...")
objects = segmentation_to_objects(segmentation_stack, properties=("area",))
tracker = btrack.BayesianTracker()
tracker.configure(datasets.cell_config())
tracker.max_search_radius = 100
tracker.volume = ((0, 1024), (0, 1024))
tracker.append(objects)
tracker.track()
tracker.optimise()
tracks = tracker.tracks
print(f"     -> {len(tracks)} tracks")

print("[4/4] Computing diagnostics...")
n_per_frame = np.array(
    [int(segmentation_stack[t].max()) for t in range(n_frames)]
)
mean_int = img_2d_normalized.mean(axis=(1, 2))
seg_mean_int = np.zeros(n_frames)
for t in range(n_frames):
    rp = regionprops(segmentation_stack[t], intensity_image=img_2d_normalized[t])
    seg_mean_int[t] = np.mean([r.mean_intensity for r in rp]) if rp else 0.0

active_per_frame = np.zeros(n_frames, dtype=int)
for tr in tracks:
    for t in tr.t:
        if 0 <= int(t) < n_frames:
            active_per_frame[int(t)] += 1

fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)

ax[0].plot(n_per_frame, "o-", color="C0")
ax[0].axhline(n_per_frame.mean(), color="grey", ls=":",
              label=f"mean={n_per_frame.mean():.1f}")
ax[0].set_ylabel("detections / frame")
ax[0].legend(loc="lower left")

ax[1].plot(active_per_frame, "o-", color="C2")
ax[1].set_ylabel("active bTrack tracks")

ax[2].plot(mean_int, "o-", color="C1")
ax[2].set_ylabel("whole-frame mean\n(normalized)")

ax[3].plot(seg_mean_int, "o-", color="C3")
ax[3].axhline(0.30, color="red", ls="--",
              label="intensity filter threshold (0.30)")
ax[3].set_ylabel("droplet mean intensity\n(inside segmentation)")
ax[3].set_xlabel("frame t")
ax[3].legend(loc="lower left")

for a in ax:
    a.axvspan(33, 34, color="red", alpha=0.10)

fig.suptitle("Diagnostic: where does the data break down?",
             fontsize=13, fontweight="bold")
fig.tight_layout()
out_path = str(PROJECT_ROOT / "figures" / "diagnostic_frame_dropoff.png")
plt.savefig(out_path, dpi=120, bbox_inches="tight")
print(f"     -> wrote {out_path}")

print()
print(f"Detections/frame  -- min={n_per_frame.min()}, "
      f"max={n_per_frame.max()}, mean={n_per_frame.mean():.1f}")
print(f"Active tracks/frame -- min={active_per_frame.min()}, "
      f"max={active_per_frame.max()}, mean={active_per_frame.mean():.1f}")
low = np.where(n_per_frame < 0.5 * n_per_frame.mean())[0].tolist()
dim = np.where(seg_mean_int < 0.30)[0].tolist()
print(f"\nFrames with <50% of mean detections: {low}")
print(f"Frames where droplet mean_intensity is below 0.30 filter: {dim}")
print("\nFirst-row dump (frame, n_detections, active_tracks, mean_int, seg_mean_int):")
for t in range(n_frames):
    print(f"  t={t:3d}  n={n_per_frame[t]:3d}  active={active_per_frame[t]:3d}  "
          f"img_mean={mean_int[t]:.3f}  seg_mean={seg_mean_int[t]:.3f}")
