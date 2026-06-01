"""Reproduce cell 4 + cell 6 of segmentation.ipynb with the loose filter
settings, and report the GLPK problem size + timing.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "btrack"))

import time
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
from btrack.utils import segmentation_to_objects

INTENSITY_THRESH = 0.20
TEMPORAL_DIST    = 30
MIN_SIZE         = 20  # <-- the user changed this from 50 to 20

print(f">>> reproducing notebook cells 4 + 6 with INTENSITY_THRESH={INTENSITY_THRESH}, "
      f"TEMPORAL_DIST={TEMPORAL_DIST}, MIN_SIZE={MIN_SIZE}")

# ----- segmentation (cell 4) -----
raw_img = io.imread(str(PROJECT_ROOT / "data" / "Droplet tracking.tif"))
raw_img_2d = np.max(raw_img, axis=1)
q = np.quantile(raw_img_2d, [0.001, 0.999], axis=(1, 2))
img_2d_normalized = np.clip(
    (raw_img_2d - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
    0, 1,
)
n_frames = len(img_2d_normalized)

binary_img_otsu = [f > threshold_otsu(f) for f in img_2d_normalized]
raw_seg = np.array([
    ndi_label(remove_small_objects(binary_img_otsu[t], min_size=MIN_SIZE))[0]
    for t in range(n_frames)
])

prop_seg = np.zeros_like(raw_seg)
for t in range(n_frames):
    fl = raw_seg[t]
    for r in regionprops(fl, intensity_image=img_2d_normalized[t]):
        if r.mean_intensity >= INTENSITY_THRESH and r.solidity >= 0.60:
            prop_seg[t][fl == r.label] = r.label
    prop_seg[t] = sk_label(prop_seg[t] > 0)

centroids = [
    {r.label: np.array(r.centroid) for r in regionprops(prop_seg[t])}
    for t in range(n_frames)
]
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
            if tree is not None and tree.query(c)[0] < TEMPORAL_DIST:
                count += 1
        if count >= 2:
            segmentation_stack[t][prop_seg[t] == lbl] = lbl
    segmentation_stack[t] = sk_label(segmentation_stack[t] > 0)

n_dets = sum(int(segmentation_stack[t].max()) for t in range(n_frames))
print(f">>> segmentation produced {n_dets} detections in {n_frames} frames")

# ----- tracking (cell 6) -----
objects = segmentation_to_objects(segmentation_stack, properties=("area",))
print(f">>> {len(objects)} objects fed to bTrack")

tracker = btrack.BayesianTracker()
tracker.configure(datasets.cell_config())
tracker.max_search_radius = 100
tracker.volume = ((0, 1024), (0, 1024))
tracker.append(objects)

t0 = time.time()
tracker.track()
t1 = time.time()
print(f">>> tracker.track()    took {t1-t0:.2f}s")

t0 = time.time()
tracker.optimise()
t1 = time.time()
print(f">>> tracker.optimise() took {t1-t0:.2f}s")

print(f">>> {len(tracker.tracks)} tracks")
