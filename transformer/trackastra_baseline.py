"""Run pretrained Trackastra (general_2d) on the droplet movie.

Loads the TIFF, runs the same 3-pass segmentation as the segmentation notebook
(Otsu, property filter, temporal persistence), then tracks with Trackastra and
prints track/division/merge counts. Uses the same detections as the bTrack run.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import label as ndi_label
from scipy.spatial import cKDTree
from skimage import io
from skimage.filters import threshold_otsu
from skimage.measure import label as sk_label
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects

# Segmentation parameters
OTSU_SCALE = 0.90
MIN_SIZE = 35
INTENSITY_THRESH = 0.22
SOLIDITY_THRESH = 0.65
TEMPORAL_DIST = 20


def segment(raw_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (normalized 2-D max-projection, integer label stack).

    Mirrors the 3-pass segmentation used by the bTrack notebook so that
    Trackastra and bTrack operate on the same detections.
    """
    T = raw_img.shape[0]

    # Max-projection over z + per-frame quantile normalization.
    maxproj = raw_img.max(axis=1)
    q = np.quantile(maxproj, [0.001, 0.999], axis=(1, 2))
    img2d_n = np.clip(
        (maxproj - q[0, :, None, None]) / (q[1, :, None, None] - q[0, :, None, None]),
        0,
        1,
    )

    # Pass 1: scaled Otsu + min-size.
    binary_otsu = [f > OTSU_SCALE * threshold_otsu(f) for f in img2d_n]
    raw_seg = np.array(
        [
            ndi_label(remove_small_objects(binary_otsu[t], min_size=MIN_SIZE))[0]
            for t in range(T)
        ]
    )

    # Pass 2: property filter (intensity + solidity).
    prop_seg = np.zeros_like(raw_seg)
    for t in range(T):
        fl = raw_seg[t]
        for r in regionprops(fl, intensity_image=img2d_n[t]):
            if r.mean_intensity >= INTENSITY_THRESH and r.solidity >= SOLIDITY_THRESH:
                prop_seg[t][fl == r.label] = r.label
        prop_seg[t] = sk_label(prop_seg[t] > 0)

    # Pass 3: temporal persistence (present in >=2 of 3 consecutive frames).
    centroids = [
        {r.label: np.array(r.centroid) for r in regionprops(prop_seg[t])}
        for t in range(T)
    ]
    seg = np.zeros_like(prop_seg)
    for t in range(T):
        trees = []
        for dt in (-1, 1):
            tn = t + dt
            if 0 <= tn < T and centroids[tn]:
                trees.append(cKDTree(np.array(list(centroids[tn].values()))))
            else:
                trees.append(None)
        for lbl, c in centroids[t].items():
            count = 1
            for tree in trees:
                if tree is not None and tree.query(c)[0] < TEMPORAL_DIST:
                    count += 1
            if count >= 2:
                seg[t][prop_seg[t] == lbl] = lbl
        seg[t] = sk_label(seg[t] > 0)

    return img2d_n.astype(np.float32), seg.astype(np.int32)


def _napari_tracks(track_graph):
    """Convert a Trackastra graph into napari (data, graph, generation) arrays.

    Returns
    -------
    data : (N, 4) array of [track_id, t, y, x]
    napari_graph : dict {child_track_id: [parent_track_id]} for the Tracks layer
    generations : (N,) int array, lineage depth per row (root = 0)
    track_ids : (N,) int array of the track id per row
    """
    from trackastra.tracking import graph_to_napari_tracks

    data, tracks_graph, _ = graph_to_napari_tracks(track_graph)
    data = np.asarray(data)
    napari_graph = {int(c): [int(p)] for c, p in tracks_graph.items()}

    # Lineage depth (generation): root tracks have no parent -> 0.
    gen_cache: dict[int, int] = {}

    def generation(tid: int) -> int:
        if tid in gen_cache:
            return gen_cache[tid]
        parent = tracks_graph.get(tid)
        g = 0 if parent is None else generation(int(parent)) + 1
        gen_cache[tid] = g
        return g

    track_ids = data[:, 0].astype(int)
    generations = np.array([generation(int(t)) for t in track_ids])
    return data, napari_graph, generations, track_ids


def visualize_napari(track_graph, img2d_n: np.ndarray, seg: np.ndarray) -> None:
    """Open a napari viewer with the movie, segmentation, and Trackastra tracks.

    Mirrors the bTrack-reference visualization in slicing.ipynb: tracks coloured
    by ``generation`` with the ``turbo`` colormap, plus the napari-arboretum
    lineage-tree dock widget. Blocks until the napari window is closed.
    """
    import napari

    data, napari_graph, generations, track_ids = _napari_tracks(track_graph)
    print(
        f"napari tracks: {data.shape}  (rows = track_id, t, y, x)\n"
        f"lineage edges : {len(napari_graph)} child->parent links"
    )

    viewer = napari.Viewer()
    viewer.add_image(
        img2d_n,
        name="raw (max-proj, normalized)",
        contrast_limits=(0, 1),
        colormap="gray",
    )
    viewer.add_labels(seg, name="segmentation", opacity=0.4)

    tracks_layer = viewer.add_tracks(
        data,
        properties={"generation": generations, "track_id": track_ids},
        graph=napari_graph,
        name="Trackastra (general_2d)",
        tail_length=30,
        tail_width=3,
        blending="translucent",
        colormap="turbo",
    )
    tracks_layer.color_by = "generation"

    try:
        viewer.window.add_plugin_dock_widget("napari-arboretum", widget_name="Arboretum")
        print("arboretum widget attached. Double-click a track to see its lineage.")
    except Exception as exc:  # pragma: no cover - optional plugin
        print(f"could not attach napari-arboretum: {exc!r}")
        print("install it with:  .venv/bin/pip install napari-arboretum")

    napari.run()


def save_figure(track_graph, img2d_n: np.ndarray, out_path: Path) -> None:
    """Overlay Trackastra tracks on the movie and plot the track-length spread."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from trackastra.tracking import graph_to_napari_tracks

    result = graph_to_napari_tracks(track_graph)
    tracks = np.asarray(result[0])  # columns: [track_id, t, y, x]

    track_ids, counts = np.unique(tracks[:, 0], return_counts=True)

    fig, (ax_img, ax_hist) = plt.subplots(1, 2, figsize=(14, 6))

    ax_img.imshow(img2d_n.mean(axis=0), cmap="gray")
    rng = np.random.default_rng(0)
    for tid in track_ids:
        rows = tracks[tracks[:, 0] == tid]
        rows = rows[np.argsort(rows[:, 1])]  # sort by time
        ax_img.plot(rows[:, 3], rows[:, 2], "-", lw=0.8, color=rng.random(3))
    ax_img.set_title(f"Trackastra tracks (n={len(track_ids)}) over mean projection")
    ax_img.set_xlabel("x")
    ax_img.set_ylabel("y")

    ax_hist.hist(counts, bins=range(1, int(counts.max()) + 2), color="steelblue")
    ax_hist.set_title("Track-length distribution")
    ax_hist.set_xlabel("track length (frames)")
    ax_hist.set_ylabel("number of tracks")
    ax_hist.axvline(counts.mean(), color="crimson", ls="--", label=f"mean={counts.mean():.1f}")
    ax_hist.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  saved figure -> {out_path}")


def summarize_graph(track_graph) -> dict:
    """Count tracks, divisions, and merges from a Trackastra track graph."""
    from trackastra.tracking import linear_chains

    n_tracks = sum(1 for _ in linear_chains(track_graph))
    divisions = [n for n in track_graph.nodes if track_graph.out_degree(n) >= 2]
    merges = [n for n in track_graph.nodes if track_graph.in_degree(n) >= 2]
    return {
        "n_nodes": track_graph.number_of_nodes(),
        "n_edges": track_graph.number_of_edges(),
        "n_tracks": n_tracks,
        "n_divisions": len(divisions),
        "n_merges": len(merges),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tif",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "Droplet tracking.tif",
        help="Path to the droplet TIFF (T, Z, Y, X).",
    )
    parser.add_argument(
        "--model", default="general_2d", help="Pretrained Trackastra model name."
    )
    parser.add_argument(
        "--mode",
        default="greedy",
        choices=["greedy_nodiv", "greedy", "ilp"],
        help="Linking mode. 'greedy' allows divisions.",
    )
    parser.add_argument("--device", default="cpu", help="torch device (cpu/cuda/mps).")
    parser.add_argument(
        "--max-distance",
        type=float,
        default=40,
        help="Max linking displacement (px). Real droplets move <20px/frame; "
        "the upstream default of 256 fabricates dish-spanning tracks.",
    )
    parser.add_argument(
        "--save-fig",
        type=Path,
        default=Path(__file__).resolve().parent / "figures" / "trackastra_baseline.png",
        help="Where to save the track overlay + length figure (set empty to skip).",
    )
    parser.add_argument(
        "--napari",
        action="store_true",
        help="Open an interactive napari viewer with the tracks (blocks; needs a display).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on frames for a quick smoke test.",
    )
    args = parser.parse_args()

    if not args.tif.exists():
        raise SystemExit(
            f"Dataset not found at {args.tif}. The TIFF is shared out-of-band; "
            "place it under data/ (see README)."
        )

    print(f"Loading {args.tif} ...")
    t0 = time.time()
    raw_img = io.imread(str(args.tif))
    if args.max_frames is not None:
        raw_img = raw_img[: args.max_frames]
    print(f"  raw shape {raw_img.shape}  ({time.time() - t0:.1f}s)")

    print("Segmenting (3-pass: Otsu -> property -> temporal) ...")
    t0 = time.time()
    img2d_n, seg = segment(raw_img)
    n_det = sum(int(seg[t].max()) for t in range(len(seg)))
    print(
        f"  {n_det} detections across {len(seg)} frames "
        f"({n_det / len(seg):.1f}/frame)  ({time.time() - t0:.1f}s)"
    )

    print(f"Loading pretrained Trackastra '{args.model}' on {args.device} ...")
    from trackastra.model import Trackastra

    model = Trackastra.from_pretrained(args.model, device=args.device)

    print(f"Tracking (mode='{args.mode}') ...")
    t0 = time.time()
    track_graph, _ = model.track(img2d_n, seg, mode=args.mode, max_distance=args.max_distance)
    print(f"  done ({time.time() - t0:.1f}s)")

    if args.save_fig and str(args.save_fig):
        print("Saving figure ...")
        save_figure(track_graph, img2d_n, args.save_fig)

    stats = summarize_graph(track_graph)
    print("\nTrackastra result:")
    print(f"  detections (input) : {n_det}")
    for k, v in stats.items():
        print(f"  {k:18s}: {v}")

    if args.napari:
        print("\nOpening napari viewer (close the window to exit) ...")
        visualize_napari(track_graph, img2d_n, seg)


if __name__ == "__main__":
    main()
