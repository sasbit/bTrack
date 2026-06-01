"""End-to-end verification that the symmetric 2-way merge hypothesis works.

Pipeline (mirrors segmentation.ipynb):
  1. Load + normalise droplet tif
  2. 3-pass Otsu+filter+temporal-persistence segmentation
  3. Run bTrack with merge enabled
  4. Report fate distribution and dump a few example merges
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "btrack"))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
from skimage import io
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects
from skimage.measure import regionprops, label as sk_label
from scipy.ndimage import label as ndi_label
from scipy.spatial import cKDTree

import btrack
from btrack import datasets
from btrack.constants import Fates
from btrack.utils import segmentation_to_objects


# ----------------------------------------------------------------- load + norm
print("[1/4] loading image ...")
raw_img = io.imread(str(PROJECT_ROOT / "data" / "Droplet tracking.tif"))
img_2d = np.max(raw_img, axis=1)
q = np.quantile(img_2d, [0.001, 0.999], axis=(1, 2))
img = np.clip(
    (img_2d - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
    0, 1,
)
n_frames = len(img)

# ------------------------------------------------------------------ 3-pass seg
print("[2/4] segmenting ...")
MIN_SIZE = 40
INTENSITY = 0.20
SOLIDITY = 0.60
TEMPORAL_DIST = 30

bin_otsu = [f > threshold_otsu(f) for f in img]
raw_seg = np.array([ndi_label(remove_small_objects(bin_otsu[t], min_size=MIN_SIZE))[0]
                    for t in range(n_frames)])

prop_seg = np.zeros_like(raw_seg)
for t in range(n_frames):
    fl = raw_seg[t]
    for r in regionprops(fl, intensity_image=img[t]):
        if r.mean_intensity >= INTENSITY and r.solidity >= SOLIDITY:
            prop_seg[t][fl == r.label] = r.label
    prop_seg[t] = sk_label(prop_seg[t] > 0)

centroids = [
    {r.label: np.array(r.centroid) for r in regionprops(prop_seg[t])}
    for t in range(n_frames)
]
seg_stack = np.zeros_like(prop_seg)
for t in range(n_frames):
    trees = []
    for dt in (-1, 1):
        tn = t + dt
        if 0 <= tn < n_frames and centroids[tn]:
            trees.append(cKDTree(np.array(list(centroids[tn].values()))))
        else:
            trees.append(None)
    for lbl, c in centroids[t].items():
        cnt = 1 + sum(tree is not None and tree.query(c)[0] < TEMPORAL_DIST
                      for tree in trees)
        if cnt >= 2:
            seg_stack[t][prop_seg[t] == lbl] = lbl
    seg_stack[t] = sk_label(seg_stack[t] > 0)

n_det = sum(seg_stack[t].max() for t in range(n_frames))
print(f"      {n_det} detections, {n_det / n_frames:.1f}/frame")

# --------------------------------------------------------------- bTrack + merge
print("[3/4] running bTrack with P_merge enabled ...")
objects = segmentation_to_objects(seg_stack, properties=("area",))
print(f"      {len(objects)} PyTrackObjects")

tracker = btrack.BayesianTracker()
tracker.configure(datasets.cell_config())
tracker.max_search_radius = 100
tracker.volume = ((0, 1024), (0, 1024))
tracker.hypothesis_model.hypotheses = [
    "P_FP", "P_init", "P_term", "P_link", "P_branch", "P_dead", "P_merge",
]

tracker.append(objects)
tracker.track()
tracker.optimise()
tracks = tracker.tracks
print(f"      {len(tracks)} tracks after global optimisation")

# ---------------------------------------------------------------- analyse fate
print("[4/4] fate distribution (post-ILP):")
fate_counts: dict[Fates, int] = {}
for t in tracks:
    f = Fates(t.fate.value) if hasattr(t.fate, "value") else t.fate
    fate_counts[f] = fate_counts.get(f, 0) + 1
for f, n in sorted(fate_counts.items(), key=lambda kv: -kv[1]):
    print(f"      {f.name:25s} {n}")

# Also enumerate raw merge hypotheses that were generated/selected
selected_merges = sum(1 for t in tracks
                      if (Fates(t.fate.value) if hasattr(t.fate, "value") else t.fate) == Fates.MERGE)
print(f"\n      MERGE fates selected by ILP: {selected_merges}")

if selected_merges:
    print("\n      First 5 example merges (track -> fate=MERGE):")
    shown = 0
    for t in tracks:
        f = Fates(t.fate.value) if hasattr(t.fate, "value") else t.fate
        if f == Fates.MERGE:
            print(f"        track id={t.ID:4d} frames=[{t.t[0]}, {t.t[-1]}] "
                  f"len={len(t.t)} parent={t.parent}")
            shown += 1
            if shown >= 5:
                break
print("done.")
