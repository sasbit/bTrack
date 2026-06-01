"""Re-run the pipeline and print every accepted MERGE hypothesis with
   - child track ID, frame of merge, centroid at that frame
   - parent_one ID + last-frame centroid
   - parent_two ID + last-frame centroid
   - the log-likelihood the ILP gave that merge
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

# ---------------------------------------------------------------- segmentation
raw_img = io.imread(str(PROJECT_ROOT / "data" / "Droplet tracking.tif"))
img_2d = np.max(raw_img, axis=1)
q = np.quantile(img_2d, [0.001, 0.999], axis=(1, 2))
img = np.clip(
    (img_2d - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
    0, 1,
)
n_frames = len(img)

MIN_SIZE, INTENSITY, SOLIDITY, TEMPORAL_DIST = 40, 0.20, 0.60, 30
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

# ------------------------------------------------------------------- bTrack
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
optimised = tracker.optimise()  # <- this is the post-ILP selected hypothesis list
tracks = tracker.tracks
by_id = {t.ID: t for t in tracks}

# ----------------------------------------------------------- accepted merges
merges = [h for h in optimised if h.hypothesis_type == Fates.MERGE]
print(f"\n{len(merges)} accepted MERGE hypotheses (parent_one + parent_two -> child)\n")
print(f"{'idx':>3} {'child':>6} {'frame':>6}  {'child (y, x)':>20}  "
      f"{'parent1':>7} {'p1 last frame':>13}  {'p1 (y, x)':>20}  "
      f"{'parent2':>7} {'p2 last frame':>13}  {'p2 (y, x)':>20}  {'logL':>9}")
print("-" * 175)

for i, h in enumerate(merges):
    child_id  = int(h.ID)
    p1_id     = int(h.parent_one_ID)
    p2_id     = int(h.parent_two_ID)

    child = by_id.get(child_id)
    p1    = by_id.get(p1_id)
    p2    = by_id.get(p2_id)

    if child is None or p1 is None or p2 is None:
        print(f"{i:>3} {child_id:>6} [track missing post-ILP cleanup]")
        continue

    print(f"{i:>3} "
          f"{child_id:>6} {child.t[0]:>6}  ({child.y[0]:>7.1f}, {child.x[0]:>7.1f})  "
          f"{p1_id:>7} {p1.t[-1]:>13}  ({p1.y[-1]:>7.1f}, {p1.x[-1]:>7.1f})  "
          f"{p2_id:>7} {p2.t[-1]:>13}  ({p2.y[-1]:>7.1f}, {p2.x[-1]:>7.1f})  "
          f"{h.log_likelihood:>9.3f}")

# also dump 10 example merges as a copy-pasteable napari helper snippet
print("\n# Napari helper — paste into a cell after running the notebook:\n")
print("examples = [")
for i, h in enumerate(merges[:10]):
    print(f"    dict(child_ID={int(h.ID)}, parent_one_ID={int(h.parent_one_ID)}, "
          f"parent_two_ID={int(h.parent_two_ID)}),")
print("]")
