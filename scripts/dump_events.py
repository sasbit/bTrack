"""Dump every accepted DIVIDE and MERGE hypothesis with track IDs,
frame numbers and (y, x) centroids so each event can be traced in napari."""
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

# ---------------- segmentation (strict parameters, matching the notebook) ----
raw_img = io.imread(str(PROJECT_ROOT / "data" / "Droplet tracking.tif"))
img_2d = np.max(raw_img, axis=1)
q = np.quantile(img_2d, [0.001, 0.999], axis=(1, 2))
img = np.clip(
    (img_2d - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
    0, 1,
)
n_frames = len(img)

OTSU_SCALE, MIN_SIZE = 1.0, 50
INTENSITY, SOLIDITY  = 0.30, 0.60
TEMPORAL_DIST        = 20

bin_otsu = [f > OTSU_SCALE * threshold_otsu(f) for f in img]
raw_seg = np.array([ndi_label(remove_small_objects(bin_otsu[t], min_size=MIN_SIZE))[0]
                    for t in range(n_frames)])
prop_seg = np.zeros_like(raw_seg)
for t in range(n_frames):
    fl = raw_seg[t]
    for r in regionprops(fl, intensity_image=img[t]):
        if r.mean_intensity >= INTENSITY and r.solidity >= SOLIDITY:
            prop_seg[t][fl == r.label] = r.label
    prop_seg[t] = sk_label(prop_seg[t] > 0)
centroids = [{r.label: np.array(r.centroid) for r in regionprops(prop_seg[t])}
             for t in range(n_frames)]
seg = np.zeros_like(prop_seg)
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
            seg[t][prop_seg[t] == lbl] = lbl
    seg[t] = sk_label(seg[t] > 0)

# ------------------------------------------------------------------- bTrack --
objects = segmentation_to_objects(seg, properties=("area",))
tracker = btrack.BayesianTracker()
tracker.configure(datasets.cell_config())
tracker.max_search_radius = 100
tracker.volume = ((0, 1024), (0, 1024))
tracker.hypothesis_model.hypotheses = [
    "P_FP", "P_init", "P_term", "P_link", "P_branch", "P_dead", "P_merge",
]
tracker.append(objects)
tracker.track()
optimised = tracker.optimise()
tracks = tracker.tracks
by_id = {t.ID: t for t in tracks}

divides = [h for h in optimised if h.hypothesis_type == Fates.DIVIDE]
merges  = [h for h in optimised if h.hypothesis_type == Fates.MERGE]

# ----------------------------------------------------------------- print --
def fmt(track, end):
    """Return '(y, x) @ t=...' for the start (end=False) or end (end=True)."""
    if track is None:
        return "n/a"
    i = -1 if end else 0
    return f"({track.y[i]:>7.1f}, {track.x[i]:>7.1f}) @ t={track.t[i]}"

print(f"\n{len(divides)} accepted DIVIDE events  (parent -> child_one + child_two)")
print(f"{len(merges)} accepted MERGE  events  (parent_one + parent_two -> child)\n")

print("=" * 105)
print(f"DIVIDES  ({len(divides)})")
print("=" * 105)
print(f"{'#':>2} {'parent':>6}  {'parent end':>26}   {'child_one':>9}  {'c1 start':>26}   "
      f"{'child_two':>9}  {'c2 start':>26}   {'logL':>7}")
print("-" * 105)
for i, h in enumerate(divides):
    p  = by_id.get(int(h.ID))
    c1 = by_id.get(int(h.child_one_ID))
    c2 = by_id.get(int(h.child_two_ID))
    print(f"{i:>2} {int(h.ID):>6}  {fmt(p,  end=True):>26}   "
          f"{int(h.child_one_ID):>9}  {fmt(c1, end=False):>26}   "
          f"{int(h.child_two_ID):>9}  {fmt(c2, end=False):>26}   "
          f"{h.log_likelihood:>7.3f}")

print()
print("=" * 105)
print(f"MERGES  ({len(merges)})")
print("=" * 105)
print(f"{'#':>2} {'child':>6}  {'child start':>26}   {'parent_one':>10}  {'p1 end':>26}   "
      f"{'parent_two':>10}  {'p2 end':>26}   {'logL':>7}")
print("-" * 105)
for i, h in enumerate(merges):
    c  = by_id.get(int(h.ID))
    p1 = by_id.get(int(h.parent_one_ID))
    p2 = by_id.get(int(h.parent_two_ID))
    print(f"{i:>2} {int(h.ID):>6}  {fmt(c,  end=False):>26}   "
          f"{int(h.parent_one_ID):>10}  {fmt(p1, end=True):>26}   "
          f"{int(h.parent_two_ID):>10}  {fmt(p2, end=True):>26}   "
          f"{h.log_likelihood:>7.3f}")
