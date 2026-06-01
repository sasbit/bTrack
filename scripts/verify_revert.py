"""Sanity-check the reverted (strict) segmentation + merge + lineage pipeline.
Mirrors the notebook end-to-end and prints the headline numbers."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "btrack"))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
from collections import deque, Counter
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


# --- load + normalise
raw_img = io.imread(str(PROJECT_ROOT / "data" / "Droplet tracking.tif"))
img_2d = np.max(raw_img, axis=1)
q = np.quantile(img_2d, [0.001, 0.999], axis=(1, 2))
img = np.clip(
    (img_2d - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
    0, 1,
)
n_frames = len(img)

# --- 3-pass segmentation (STRICT, reverted parameters)
OTSU_SCALE, MIN_SIZE = 1.0, 50
INTENSITY, SOLIDITY  = 0.30, 0.60
TEMPORAL_DIST        = 20

bin_otsu = [f > OTSU_SCALE * threshold_otsu(f) for f in img]
raw_seg = np.array([ndi_label(remove_small_objects(bin_otsu[t], min_size=MIN_SIZE))[0]
                    for t in range(n_frames)])
print(f'pass 1: {sum(raw_seg[t].max() for t in range(n_frames))} detections')

prop_seg = np.zeros_like(raw_seg)
for t in range(n_frames):
    fl = raw_seg[t]
    for r in regionprops(fl, intensity_image=img[t]):
        if r.mean_intensity >= INTENSITY and r.solidity >= SOLIDITY:
            prop_seg[t][fl == r.label] = r.label
    prop_seg[t] = sk_label(prop_seg[t] > 0)
print(f'pass 2: {sum(prop_seg[t].max() for t in range(n_frames))} detections')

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
n_det = sum(seg[t].max() for t in range(n_frames))
print(f'pass 3: {n_det} detections, {n_det / n_frames:.1f}/frame')

# --- bTrack + merge enabled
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
tracker.optimise()
tracks = tracker.tracks
print(f'\n{len(tracks)} tracks')

# --- fate breakdown
counts = Counter()
for t in tracks:
    f = Fates(t.fate.value) if hasattr(t.fate, "value") else t.fate
    counts[f.name] += 1
print('\nfate distribution:')
for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
    print(f'  {k:25s} {v}')

# --- lineage sanity (uses the patched root convention)
by_id = {t.ID: t for t in tracks}
def is_root(t):
    return (t.parent is None or t.parent == 0
            or t.parent == t.ID or t.parent not in by_id)
roots = [t for t in tracks if is_root(t)]
forest = []
for r in roots:
    members, q, seen = [], deque([r.ID]), set()
    while q:
        n = q.popleft()
        if n in seen or n not in by_id:
            continue
        seen.add(n)
        members.append(by_id[n])
        q.extend(by_id[n].children)
    forest.append(members)
sizes = [len(tree) for tree in forest]
print(f'\nlineage forest: {len(forest)} roots, '
      f'tree-size min/median/max = {min(sizes)}/{int(np.median(sizes))}/{max(sizes)}')
print('done.')
