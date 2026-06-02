"""Evaluate the merge-trained Trackastra model.

On held-out synthetic movies, run inference plus the merge-aware decoder and
compute merge recall/precision against the known lineage. On the real movie, run
the same pipeline and report the recovered merge count. Since the synthetic
masks share per-frame labels with the lineage, a candidate-graph node
(time, label) maps directly to a ground-truth node, so merge matching is exact.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from trackastra.model import TrackingTransformer
from trackastra.model.predict import predict_windows
from trackastra.data.wrfeat import build_windows, get_features
from trackastra.tracking import build_graph

TRANS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TRANS))
from merge_decoder import compute_node_areas, graph_metrics, track_merge_aware  # noqa: E402
from trackastra_baseline import segment  # noqa: E402

from .synthetic import simulate_movie  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parent / "model_merge"


def load_model(model_dir: Path = MODEL_DIR) -> TrackingTransformer:
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text())
    model = TrackingTransformer(**cfg)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    model.eval()
    print(f"loaded merge model (causal_norm={cfg['causal_norm']}) from {model_dir}")
    return model


class _Silent:
    def __init__(self, it=None, *a, **k):
        self.it = it if it is not None else []

    def __iter__(self):
        return iter(self.it)

    def __call__(self, it=None, *a, **k):
        return iter(it if it is not None else [])

    def update(self, *a, **k):
        pass

    def close(self):
        pass


def infer_candidate_graph(model, imgs, masks, max_distance: float = 256, max_neighbors: int = 10):
    feats = get_features(detections=masks, imgs=imgs, features="wrfeat", ndim=2, progbar_class=_Silent)
    windows = build_windows(feats, window_size=model.config["window"], as_torch=True, progbar_class=_Silent)
    pred = predict_windows(
        windows=windows, features=feats, model=model,
        edge_threshold=0.05, spatial_dim=2, batch_size=1, progbar_class=_Silent,
    )
    G = build_graph(nodes=pred["nodes"], weights=pred["weights"],
                    max_distance=max_distance, max_neighbors=max_neighbors, delta_t=1)
    return G


def edge_length_stats(graph) -> dict:
    """Euclidean displacement of every linked edge - to sanity-check plausibility."""
    lens = []
    for u, v in graph.edges:
        cu = np.asarray(graph.nodes[u]["coords"], dtype=float)
        cv = np.asarray(graph.nodes[v]["coords"], dtype=float)
        lens.append(float(np.linalg.norm(cu - cv)))
    if not lens:
        return {}
    lens = np.array(lens)
    return {
        "median_px": round(float(np.median(lens)), 1),
        "p95_px": round(float(np.percentile(lens, 95)), 1),
        "max_px": round(float(lens.max()), 1),
        "n_over_50px": int((lens > 50).sum()),
    }


def node_tl(graph, n):
    d = graph.nodes[n]
    return (int(d["time"]), int(d["label"]))


def eval_synthetic(model, n_movies=8, seed0=1000, threshold=0.5, mass_tol=0.4):
    tp = fp = n_gt = 0
    for k in range(n_movies):
        movie = simulate_movie(seed=seed0 + k)
        gt_merges = {n for n in movie.lineage if movie.lineage.in_degree(n) >= 2}
        n_gt += len(gt_merges)

        G = infer_candidate_graph(model, movie.imgs, movie.masks)
        areas = compute_node_areas(G, movie.masks)
        sol = track_merge_aware(G, areas, threshold=threshold, mass_rel_tol=mass_tol)

        recovered = {node_tl(sol, n) for n in sol.nodes if sol.in_degree(n) >= 2}
        tp += len(recovered & gt_merges)
        fp += len(recovered - gt_merges)
    recall = tp / n_gt if n_gt else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    return {"gt_merges": n_gt, "recovered_TP": tp, "false_pos": fp,
            "recall": round(recall, 3), "precision": round(precision, 3)}


def eval_real(model, tif: Path, threshold=0.5, mass_tol=0.4, max_distance=40):
    from skimage import io

    raw = io.imread(str(tif))
    img2d_n, seg = segment(raw)
    G = infer_candidate_graph(model, img2d_n, seg, max_distance=max_distance)
    areas = compute_node_areas(G, seg)
    sol_base = track_merge_aware(G, areas, threshold=threshold, mass_rel_tol=1e9, max_parents=1)
    sol = track_merge_aware(G, areas, threshold=threshold, mass_rel_tol=mass_tol)
    return {
        "detections": G.number_of_nodes(),
        "merge_trained_decode": graph_metrics(sol),
        "no_merge_decode": graph_metrics(sol_base),
    }


def _solution_to_tracklets(sol):
    """Assign a track id per node, splitting at division/merge points.

    Returns data array (N,4) = [track_id, t, y, x] for a napari Tracks layer.
    A node starts a new tracklet if it has !=1 parent (merge child or root) or
    its single parent itself branches (division).
    """
    starts = []
    for n in sol.nodes:
        if sol.in_degree(n) != 1:
            starts.append(n)
        else:
            parent = next(iter(sol.predecessors(n)))
            if sol.out_degree(parent) > 1:
                starts.append(n)
    start_set = set(starts)

    data = []
    for tid, s in enumerate(starts, start=1):
        cur = s
        while True:
            d = sol.nodes[cur]
            data.append([tid, int(d["time"]), float(d["coords"][0]), float(d["coords"][1])])
            succ = list(sol.successors(cur))
            nxt = [c for c in succ if sol.in_degree(c) == 1 and c not in start_set]
            if len(succ) == 1 and len(nxt) == 1:
                cur = nxt[0]
            else:
                break
    return np.array(data, dtype=float)


def visualize_napari(model, tif: Path, threshold=0.5, mass_tol=0.4, max_distance=40):
    """Open napari with the merge-trained model's tracks; highlight merge events."""
    import napari
    from skimage import io

    raw = io.imread(str(tif))
    img2d_n, seg = segment(raw)
    G = infer_candidate_graph(model, img2d_n, seg, max_distance=max_distance)
    areas = compute_node_areas(G, seg)
    sol = track_merge_aware(G, areas, threshold=threshold, mass_rel_tol=mass_tol)
    print(f"edge-length stats (max_distance={max_distance}px): {edge_length_stats(sol)}")

    tracks = _solution_to_tracklets(sol)
    merge_pts = np.array(
        [[sol.nodes[n]["time"], sol.nodes[n]["coords"][0], sol.nodes[n]["coords"][1]]
         for n in sol.nodes if sol.in_degree(n) >= 2],
        dtype=float,
    )
    div_pts = np.array(
        [[sol.nodes[n]["time"], sol.nodes[n]["coords"][0], sol.nodes[n]["coords"][1]]
         for n in sol.nodes if sol.out_degree(n) >= 2],
        dtype=float,
    )
    print(f"tracks: {len(np.unique(tracks[:, 0]))} | merges: {len(merge_pts)} | divisions: {len(div_pts)}")

    viewer = napari.Viewer()
    viewer.add_image(img2d_n, name="raw (max-proj)", contrast_limits=(0, 1), colormap="gray")
    viewer.add_labels(seg, name="segmentation", opacity=0.3)
    viewer.add_tracks(tracks, name="merge-trained tracks", tail_length=30, tail_width=3, colormap="turbo")
    if len(div_pts):
        viewer.add_points(div_pts, name="divisions", size=18, border_color="cyan",
                          face_color="transparent", symbol="o")
    if len(merge_pts):
        viewer.add_points(merge_pts, name="MERGE events", size=22, border_color="red",
                          face_color="transparent", symbol="o", border_width=0.25)
    print("napari open. Red = merge events (the capability the pretrained model lacks).")
    napari.run()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--synthetic-movies", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--mass-tol", type=float, default=0.4)
    p.add_argument("--real-tif", type=Path, default=TRANS.parent / "data" / "Droplet tracking.tif")
    p.add_argument("--skip-real", action="store_true")
    p.add_argument("--napari", action="store_true", help="Open napari viewer (blocks; needs display).")
    p.add_argument("--max-distance", type=float, default=40,
                   help="Max linking displacement (px). Real droplets move <20px/frame.")
    args = p.parse_args()

    model = load_model(args.model_dir)

    if args.napari:
        visualize_napari(model, args.real_tif, threshold=args.threshold,
                         mass_tol=args.mass_tol, max_distance=args.max_distance)
        return

    print(f"\nSynthetic held-out evaluation (decoder threshold = {args.threshold}):")
    res = eval_synthetic(model, n_movies=args.synthetic_movies, threshold=args.threshold, mass_tol=args.mass_tol)
    for k, v in res.items():
        print(f"  {k:14s}: {v}")

    if not args.skip_real and args.real_tif.exists():
        print("\nReal droplet movie:")
        rr = eval_real(model, args.real_tif, threshold=args.threshold, mass_tol=args.mass_tol)
        for k, v in rr.items():
            print(f"  {k}: {v}")
    elif not args.skip_real:
        print(f"\n(real movie not found at {args.real_tif}; skipping)")


if __name__ == "__main__":
    main()
