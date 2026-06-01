"""Quick check: how many detections do we get at different OTSU_SCALE values?
Same Pass-2 and Pass-3 filters as the notebook.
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

raw_img = io.imread(str(PROJECT_ROOT / "data" / "Droplet tracking.tif"))
raw_img_2d = np.max(raw_img, axis=1)
q = np.quantile(raw_img_2d, [0.001, 0.999], axis=(1, 2))
img_2d_normalized = np.clip(
    (raw_img_2d - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
    0, 1,
)
n_frames = len(img_2d_normalized)

def pipeline(otsu_scale, min_size=40, intensity=0.20, solidity=0.60, temporal=30):
    binary = [f > otsu_scale * threshold_otsu(f) for f in img_2d_normalized]
    raw_seg = np.array([
        ndi_label(remove_small_objects(binary[t], min_size=min_size))[0]
        for t in range(n_frames)
    ])

    prop_seg = np.zeros_like(raw_seg)
    for t in range(n_frames):
        fl = raw_seg[t]
        for r in regionprops(fl, intensity_image=img_2d_normalized[t]):
            if r.mean_intensity >= intensity and r.solidity >= solidity:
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
                if tree is not None and tree.query(c)[0] < temporal:
                    count += 1
            if count >= 2:
                seg_stack[t][prop_seg[t] == lbl] = lbl
        seg_stack[t] = sk_label(seg_stack[t] > 0)

    return seg_stack

print(f"{'scale':>6} {'pass1':>8} {'pass2':>8} {'pass3':>8} {'peak/frame':>11} {'mean/frame':>11}")
print("-" * 60)
for scale in [1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]:
    # quick: count pass-1 separately for context
    binary = [f > scale * threshold_otsu(f) for f in img_2d_normalized]
    raw_seg = np.array([
        ndi_label(remove_small_objects(binary[t], min_size=40))[0]
        for t in range(n_frames)
    ])
    pass1 = sum(int(raw_seg[t].max()) for t in range(n_frames))

    seg = pipeline(scale)
    per_frame = np.array([int(seg[t].max()) for t in range(n_frames)])
    pass3 = per_frame.sum()
    pass2 = pass3  # we don't compute pass2 separately, just give pass3 here
    print(f"{scale:>6.2f} {pass1:>8d} {'-':>8s} {pass3:>8d} {per_frame.max():>11d} {per_frame.mean():>11.1f}")
