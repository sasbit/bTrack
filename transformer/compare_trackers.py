"""Compare bTrack and pretrained Trackastra on the same detections.

Both trackers run on a single shared segmentation, and divisions/merges are
counted the same way for each so the numbers are comparable.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from skimage.measure import regionprops

from trackastra_baseline import _napari_tracks, segment

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def records_from_seg(seg: np.ndarray) -> list[dict]:
    """Centroid table (t, x, y) for every labelled object in the stack."""
    records = []
    for t in range(len(seg)):
        for r in regionprops(seg[t]):
            records.append({"t": int(t), "y": float(r.centroid[0]), "x": float(r.centroid[1])})
    return records


def lineage_metrics(track_ids: np.ndarray, child_to_parents: dict) -> dict:
    """Count tracks / divisions / merges from a napari-style lineage graph.

    Applied identically to both trackers for a fair comparison.
    - division: a parent track that has >= 2 distinct children
    - merge:    a child track that has >= 2 parents
    """
    n_tracks = int(len(np.unique(track_ids)))
    parent_child_count: Counter = Counter()
    n_merges = 0
    for child, parents in child_to_parents.items():
        parents = list(parents)
        if len(parents) >= 2:
            n_merges += 1
        for p in parents:
            parent_child_count[p] += 1
    n_divisions = sum(1 for c in parent_child_count.values() if c >= 2)
    return {"n_tracks": n_tracks, "n_divisions": n_divisions, "n_merges": n_merges}


def run_trackastra(img2d_n: np.ndarray, seg: np.ndarray, mode: str, device: str, max_distance: float = 40):
    from trackastra.model import Trackastra

    model = Trackastra.from_pretrained("general_2d", device=device)
    t0 = time.time()
    track_graph, _ = model.track(img2d_n, seg, mode=mode, max_distance=max_distance)
    elapsed = time.time() - t0
    data, napari_graph, _, track_ids = _napari_tracks(track_graph)
    metrics = lineage_metrics(track_ids, napari_graph)
    metrics["seconds"] = round(elapsed, 1)
    return metrics, (data, napari_graph)


def run_btrack(records: list[dict], volume=((0, 1024), (0, 1024)), max_search_radius: float = 40):
    sys.path.insert(0, str(PROJECT_ROOT / "btrack"))
    import btrack
    from btrack import datasets
    from btrack.constants import Fates
    from btrack.io import objects_from_dict
    from btrack.utils import tracks_to_napari

    n = len(records)
    d = {
        "t": np.array([r["t"] for r in records], dtype=float),
        "x": np.array([r["x"] for r in records], dtype=float),
        "y": np.array([r["y"] for r in records], dtype=float),
        "z": np.zeros(n, dtype=float),
        "label": np.full(n, 5, dtype=float),  # constants.States.NULL
        "ID": np.arange(n, dtype=float),
    }
    objects = objects_from_dict(d)

    tracker = btrack.BayesianTracker()
    tracker.configure(datasets.cell_config())
    tracker.max_search_radius = max_search_radius
    tracker.volume = volume
    tracker.hypothesis_model.hypotheses = [
        "P_FP", "P_init", "P_term", "P_link", "P_branch", "P_dead", "P_merge"
    ]
    tracker.append(objects)
    t0 = time.time()
    tracker.track()
    # count events from the accepted hypotheses; the napari graph keeps only one
    # parent per track, so merges can't be read off it
    optimised = tracker.optimise()
    elapsed = time.time() - t0

    tracks = tracker.tracks
    data, _props, graph = tracks_to_napari(tracks, ndim=2)
    metrics = {
        "n_tracks": len(tracks),
        "n_divisions": sum(1 for h in optimised if h.hypothesis_type == Fates.DIVIDE),
        "n_merges": sum(1 for h in optimised if h.hypothesis_type == Fates.MERGE),
        "seconds": round(elapsed, 1),
    }
    return metrics, (np.asarray(data), graph)


def save_comparison_figure(img2d_n, ta_data, bt_data, out_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = img2d_n.mean(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, (name, data) in zip(axes, [("bTrack", bt_data), ("Trackastra", ta_data)]):
        ax.imshow(bg, cmap="gray")
        rng = np.random.default_rng(0)
        for tid in np.unique(data[:, 0]):
            rows = data[data[:, 0] == tid]
            rows = rows[np.argsort(rows[:, 1])]
            ax.plot(rows[:, 3], rows[:, 2], "-", lw=0.7, color=rng.random(3))
        ax.set_title(f"{name}  ({len(np.unique(data[:, 0]))} tracks)")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"saved comparison figure -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tif", type=Path, default=PROJECT_ROOT / "data" / "Droplet tracking.tif"
    )
    parser.add_argument("--mode", default="greedy", choices=["greedy_nodiv", "greedy", "ilp"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--max-distance", type=float, default=40,
        help="Max linking displacement (px), applied to BOTH trackers for a fair "
        "comparison. Real droplets move <20px/frame.",
    )
    parser.add_argument(
        "--save-fig", type=Path, default=Path(__file__).resolve().parent / "figures" / "compare_trackers.png"
    )
    args = parser.parse_args()

    if not args.tif.exists():
        raise SystemExit(f"Dataset not found at {args.tif} (shared out-of-band; see README).")

    from skimage import io

    print(f"Loading {args.tif} ...")
    raw_img = io.imread(str(args.tif))
    if args.max_frames is not None:
        raw_img = raw_img[: args.max_frames]

    print("Segmenting once (shared detection set) ...")
    img2d_n, seg = segment(raw_img)
    records = records_from_seg(seg)
    n_det = len(records)
    print(f"  {n_det} detections across {len(seg)} frames ({n_det / len(seg):.1f}/frame)")

    print(f"\nRunning Trackastra (general_2d, max_distance={args.max_distance}px) ...")
    ta_metrics, ta_viz = run_trackastra(img2d_n, seg, args.mode, args.device, max_distance=args.max_distance)

    print(f"Running bTrack (cell_config + P_merge, max_search_radius={args.max_distance}px) ...")
    bt_metrics, bt_viz = run_btrack(records, max_search_radius=args.max_distance)

    print(f"\nComparison on identical detections (n={n_det})")
    header = f"{'metric':<14}{'bTrack':>14}{'Trackastra':>16}"
    print(header)
    print("-" * len(header))
    for key in ("n_tracks", "n_divisions", "n_merges", "seconds"):
        print(f"{key:<14}{bt_metrics[key]:>14}{ta_metrics[key]:>16}")
    print("-" * len(header))
    print(
        "bTrack events counted from accepted optimiser hypotheses (DIVIDE/MERGE);\n"
        "Trackastra events from its lineage graph. Trackastra cannot represent merges."
    )

    if args.save_fig and str(args.save_fig):
        save_comparison_figure(img2d_n, ta_viz[0], bt_viz[0], args.save_fig)


if __name__ == "__main__":
    main()
