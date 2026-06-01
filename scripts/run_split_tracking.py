"""Standalone reproduction of cells 0-14 of segmentation.ipynb.

Runs the full segmentation pipeline, then performs:
  1. The original single-segment bTrack run (section 3).
  2. The new two-stage split run (section 7).

Prints comparison stats and saves a static visualization of split tracks
overlaid on the max-projection at frame 11 (peak of Run 1) and frame 44
(peak of Run 2).

Outputs:
  figures/split_tracking_comparison.png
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

# --------------------------------------------------------------------------
# Sections 1-2: load + segment
# --------------------------------------------------------------------------
print("[1] loading...")
raw_img = io.imread(str(PROJECT_ROOT / "data" / "Droplet tracking.tif"))
raw_img_2d = np.max(raw_img, axis=1)
q = np.quantile(raw_img_2d, [0.001, 0.999], axis=(1, 2))
img_2d_normalized = np.clip(
    (raw_img_2d - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
    0, 1,
)
n_frames = len(img_2d_normalized)

print("[2] segmenting...")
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

# --------------------------------------------------------------------------
# Section 3: original single-segment run (baseline)
# --------------------------------------------------------------------------
print("[3] baseline (single-segment) bTrack...")
objects = segmentation_to_objects(segmentation_stack, properties=("area",))
tracker = btrack.BayesianTracker()
tracker.configure(datasets.cell_config())
tracker.max_search_radius = 100
tracker.volume = ((0, 1024), (0, 1024))
tracker.append(objects)
tracker.track()
tracker.optimise()
tracks = tracker.tracks

# --------------------------------------------------------------------------
# Section 7: split tracking
# --------------------------------------------------------------------------
def track_segment(seg_stack, t_start, t_end, label):
    sub = seg_stack[t_start:t_end]
    objs = segmentation_to_objects(sub, properties=("area",))
    for o in objs:
        o.t = int(o.t) + t_start
    tr = btrack.BayesianTracker()
    tr.configure(datasets.cell_config())
    tr.max_search_radius = 100
    tr.volume = ((0, 1024), (0, 1024))
    tr.append(objs)
    tr.track()
    tr.optimise()
    print(f"     [{label}] frames {t_start}-{t_end-1}: "
          f"{len(objs)} detections -> {len(tr.tracks)} tracks")
    return tr.tracks

print("[4] split tracking...")
tracks_run1 = track_segment(segmentation_stack,  2, 35, "Run 1")
tracks_run2 = track_segment(segmentation_stack, 37, 62, "Run 2")

max_id_run1 = max((t.ID for t in tracks_run1), default=0)
for t in tracks_run2:
    t.ID += max_id_run1
tracks_split = list(tracks_run1) + list(tracks_run2)

# --------------------------------------------------------------------------
# Comparison stats
# --------------------------------------------------------------------------
def stats(ts, label):
    L = [len(t) for t in ts]
    if not L:
        return f"  {label:30s}  (empty)"
    return (f"  {label:30s}  n={len(ts):3d}  "
            f"median={np.median(L):4.1f}  max={max(L):3d}  "
            f">10frames={sum(1 for x in L if x > 10):3d}  "
            f">25frames={sum(1 for x in L if x > 25):3d}")

print("\n" + "=" * 78)
print("BEFORE vs AFTER")
print("=" * 78)
print(stats(tracks,        "combined (old, single)"))
print(stats(tracks_run1,   "Run 1 only"))
print(stats(tracks_run2,   "Run 2 only"))
print(stats(tracks_split,  "split (Run1 + Run2)"))
print("=" * 78)

# Fates breakdown for split
from collections import Counter
fates_old   = Counter(str(t.fate).split(".")[-1] for t in tracks)
fates_split = Counter(str(t.fate).split(".")[-1] for t in tracks_split)
print(f"\nFates -- baseline:  {dict(fates_old)}")
print(f"Fates -- split:     {dict(fates_split)}")

# --------------------------------------------------------------------------
# Static visualization
# --------------------------------------------------------------------------
print("\n[5] rendering comparison plot...")
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

for ax, (snapshot_t, run_label) in zip(axes, [(11, "Run 1 peak (frame 11)"),
                                                (44, "Run 2 peak (frame 44)")]):
    ax.imshow(img_2d_normalized[snapshot_t], cmap="gray", vmin=0, vmax=1)
    for tr in tracks_split:
        if snapshot_t in tr.t:
            color = "tab:cyan" if tr.ID <= max_id_run1 else "tab:orange"
            ax.plot(tr.x, tr.y, "-", color=color, linewidth=1.0, alpha=0.7)
            i = list(tr.t).index(snapshot_t)
            ax.plot(tr.x[i], tr.y[i], "o", color=color, markersize=4,
                    markeredgecolor="white", markeredgewidth=0.5)
    ax.set_title(run_label, fontsize=12, fontweight="bold")
    ax.set_xlim(0, 1024)
    ax.set_ylim(1024, 0)
    ax.set_xticks([]); ax.set_yticks([])

# Custom legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="tab:cyan",   label=f"Run 1 tracks ({len(tracks_run1)})"),
    Patch(facecolor="tab:orange", label=f"Run 2 tracks ({len(tracks_run2)})"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, -0.02), fontsize=11)
fig.suptitle("Split-tracking overlay (peak frame of each run)",
             fontsize=14, fontweight="bold")
fig.tight_layout()
out = str(PROJECT_ROOT / "figures" / "split_tracking_comparison.png")
plt.savefig(out, dpi=120, bbox_inches="tight")
print(f"     -> wrote {out}")

# Track length histogram
fig2, ax2 = plt.subplots(1, 1, figsize=(10, 5))
bins = np.arange(0, 65, 2)
ax2.hist([len(t) for t in tracks],       bins=bins, alpha=0.55,
         label=f"single-segment (n={len(tracks)})", color="tab:gray")
ax2.hist([len(t) for t in tracks_split], bins=bins, alpha=0.55,
         label=f"split tracking (n={len(tracks_split)})", color="tab:green")
ax2.set_xlabel("track length (frames)")
ax2.set_ylabel("# tracks")
ax2.set_title("Track length distribution: before vs after split")
ax2.legend()
ax2.grid(True, alpha=0.3)
out2 = str(PROJECT_ROOT / "figures" / "split_tracking_lengths.png")
plt.savefig(out2, dpi=120, bbox_inches="tight")
print(f"     -> wrote {out2}")
