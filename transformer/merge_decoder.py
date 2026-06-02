"""Merge-aware decoder over Trackastra's candidate graph.

Trackastra builds a candidate graph with edge affinities and decodes it with
``track_greedy``, which forbids a node from having two parents. This module
reuses the same candidate graph and affinities but allows a second parent when
mass conservation supports it (the child is larger than either parent and its
area is close to the sum of the parent areas), so we can check whether the
pretrained affinities already encode merges.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import networkx as nx
import numpy as np
from skimage.measure import regionprops

from trackastra_baseline import segment

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def compute_node_areas(candidate_graph: nx.DiGraph, seg: np.ndarray) -> dict:
    """Map each candidate-graph node id -> detection area, via (time, label)."""
    area_by_tl: dict[tuple[int, int], float] = {}
    for t in range(len(seg)):
        for r in regionprops(seg[t]):
            area_by_tl[(t, int(r.label))] = float(r.area)
    areas: dict = {}
    for n, d in candidate_graph.nodes(data=True):
        areas[n] = area_by_tl.get((int(d["time"]), int(d["label"])))
    return areas


def _merge_mass_ok(child, parents, areas, rel_tol: float) -> bool:
    """A merge is accepted only if it is physically plausible.

    - every area must be known
    - the child must be larger than any single parent (coalescence grows the blob)
    - the summed parent area must be within ``rel_tol`` of the child area
    """
    a_child = areas.get(child)
    a_parents = [areas.get(p) for p in parents]
    if a_child is None or any(a is None for a in a_parents):
        return False
    if a_child <= max(a_parents):
        return False
    return abs(a_child - sum(a_parents)) / a_child <= rel_tol


def track_merge_aware(
    candidate_graph: nx.DiGraph,
    areas: dict,
    *,
    threshold: float = 0.5,
    allow_divisions: bool = True,
    max_parents: int = 2,
    mass_rel_tol: float = 0.4,
) -> nx.DiGraph:
    """Greedy decoder mirroring ``track_greedy`` but permitting mass-conserving merges.

    Edges are processed in descending affinity order. An edge ``node_in -> node_out``
    is accepted if the parent has spare out-degree (<=2 with divisions) and the
    child either has no parent yet, or gaining a second parent passes the mass-
    conservation gate.
    """
    sol = nx.DiGraph()
    edges = sorted(
        candidate_graph.edges(data=True),
        key=lambda e: e[2]["weight"],
        reverse=True,
    )

    for node_in, node_out, feat in edges:
        w = feat["weight"]
        if w < threshold:
            break

        max_out = 2 if allow_divisions else 1
        if node_in in sol and sol.out_degree(node_in) >= max_out:
            continue

        indeg = sol.in_degree(node_out) if node_out in sol else 0
        if indeg >= max_parents:
            continue
        if indeg >= 1:
            # This would create a merge: gate on mass conservation.
            cand_parents = list(sol.predecessors(node_out)) + [node_in]
            if not _merge_mass_ok(node_out, cand_parents, areas, mass_rel_tol):
                continue

        for n in (node_in, node_out):
            if n not in sol:
                sol.add_node(n, **candidate_graph.nodes[n])
        sol.add_edge(node_in, node_out, weight=w)

    return sol


def graph_metrics(graph: nx.DiGraph) -> dict:
    """Tracks / divisions / merges directly from graph degrees."""
    divisions = sum(1 for n in graph.nodes if graph.out_degree(n) >= 2)
    merges = sum(1 for n in graph.nodes if graph.in_degree(n) >= 2)
    try:
        from trackastra.tracking import linear_chains

        n_tracks = sum(1 for _ in linear_chains(graph))
    except Exception:
        n_tracks = nx.number_weakly_connected_components(graph)
    return {"n_tracks": n_tracks, "n_divisions": divisions, "n_merges": merges}


def save_figure(solution, candidate_areas, img2d_n, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(img2d_n.mean(axis=0), cmap="gray")

    # Draw edges as light segments.
    for u, v in solution.edges:
        cu, cv = solution.nodes[u]["coords"], solution.nodes[v]["coords"]
        ax.plot([cu[1], cv[1]], [cu[0], cv[0]], "-", color="deepskyblue", lw=0.5, alpha=0.6)

    # Highlight merge events (child nodes with >=2 parents) in red.
    n_merge_nodes = 0
    for n in solution.nodes:
        if solution.in_degree(n) >= 2:
            n_merge_nodes += 1
            c = solution.nodes[n]["coords"]
            ax.plot(c[1], c[0], "o", mfc="none", mec="red", ms=12, mew=1.5)

    ax.set_title(f"Merge-aware decode: {n_merge_nodes} merge events (red circles)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"saved figure -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tif", type=Path, default=PROJECT_ROOT / "data" / "Droplet tracking.tif")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5, help="Min edge affinity.")
    parser.add_argument(
        "--max-distance",
        type=float,
        default=40,
        help="Max linking displacement (px). Real droplets move <20px/frame.",
    )
    parser.add_argument(
        "--mass-tol",
        type=float,
        default=0.4,
        help="Relative tolerance for the merge mass-conservation gate.",
    )
    parser.add_argument(
        "--save-fig", type=Path, default=Path(__file__).resolve().parent / "figures" / "merge_decoder.png"
    )
    args = parser.parse_args()

    if not args.tif.exists():
        raise SystemExit(f"Dataset not found at {args.tif} (shared out-of-band; see README).")

    from skimage import io

    print(f"Loading {args.tif} ...")
    raw_img = io.imread(str(args.tif))
    if args.max_frames is not None:
        raw_img = raw_img[: args.max_frames]

    print("Segmenting (shared 3-pass pipeline) ...")
    img2d_n, seg = segment(raw_img)
    n_det = sum(int(seg[t].max()) for t in range(len(seg)))
    print(f"  {n_det} detections across {len(seg)} frames")

    print("Predicting affinities with pretrained Trackastra (general_2d) ...")
    from trackastra.model import Trackastra
    from trackastra.tracking import build_graph, track_greedy

    model = Trackastra.from_pretrained("general_2d", device=args.device)
    predictions = model._predict(img2d_n, seg)
    candidate_graph = build_graph(
        nodes=predictions["nodes"],
        weights=predictions["weights"],
        max_distance=args.max_distance,
        max_neighbors=10,
        delta_t=1,
    )
    print(
        f"  candidate graph: {candidate_graph.number_of_nodes()} nodes, "
        f"{candidate_graph.number_of_edges()} candidate edges"
    )

    areas = compute_node_areas(candidate_graph, seg)
    n_with_area = sum(1 for v in areas.values() if v is not None)
    print(f"  areas resolved for {n_with_area}/{len(areas)} nodes")

    print("Decoding (baseline greedy, merges forbidden) ...")
    t0 = time.time()
    base = track_greedy(candidate_graph, threshold=args.threshold)
    base_metrics = graph_metrics(base)
    base_metrics["seconds"] = round(time.time() - t0, 2)

    print(f"Decoding (merge-aware, threshold={args.threshold}, mass_tol={args.mass_tol}) ...")
    t0 = time.time()
    merged = track_merge_aware(
        candidate_graph, areas, threshold=args.threshold, mass_rel_tol=args.mass_tol
    )
    merged_metrics = graph_metrics(merged)
    merged_metrics["seconds"] = round(time.time() - t0, 2)

    print("\nmerge-aware decoding over pretrained Trackastra affinities")
    header = f"{'metric':<14}{'greedy (no merge)':>20}{'merge-aware':>16}"
    print(header)
    print("-" * len(header))
    for key in ("n_tracks", "n_divisions", "n_merges", "seconds"):
        print(f"{key:<14}{base_metrics[key]:>20}{merged_metrics[key]:>16}")

    # Second-parent affinity, and how many merges survive as the threshold is
    # relaxed (still requiring mass conservation). Tells us whether the limit is
    # the decoder or the network not proposing merge edges.
    multi = [n for n in candidate_graph.nodes if candidate_graph.in_degree(n) >= 2]
    second_w = [
        sorted((candidate_graph[u][n]["weight"] for u in candidate_graph.predecessors(n)), reverse=True)[1]
        for n in multi
    ]
    print("\nCandidate-graph merge structure:")
    print(f"  children with >=2 candidate parents : {len(multi)}")
    if second_w:
        print(
            f"  2nd-parent affinity (min/median/max): "
            f"{min(second_w):.3f} / {float(np.median(second_w)):.3f} / {max(second_w):.3f}"
            f"   (decoder threshold = {args.threshold})"
        )

    print("\nThreshold sweep (merges recovered, mass_tol=%.2f):" % args.mass_tol)
    print(f"  {'affinity threshold':<22}{'merges':>8}")
    for thr in (0.5, 0.25, 0.1, 0.0):
        mm = track_merge_aware(candidate_graph, areas, threshold=thr, mass_rel_tol=args.mass_tol)
        print(f"  {thr:<22}{graph_metrics(mm)['n_merges']:>8}")
    upper = track_merge_aware(candidate_graph, areas, threshold=0.0, mass_rel_tol=1e9)
    print(f"  upper bound (no mass gate, thr=0): {graph_metrics(upper)['n_merges']}")

    if args.save_fig and str(args.save_fig):
        # relaxed threshold so the figure shows the mass-conserving merge sites
        viz = track_merge_aware(candidate_graph, areas, threshold=0.0, mass_rel_tol=args.mass_tol)
        save_figure(viz, areas, img2d_n, args.save_fig)


if __name__ == "__main__":
    main()
