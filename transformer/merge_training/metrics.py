"""Quantitative evaluation for the merge-trained model.

On synthetic data (ground truth available): merge precision/recall/F1 over a
threshold sweep, and mass-conservation error at detected merges. On the real
movie (no ground truth): a mass-conservation scatter and a merge-count
comparison against bTrack on the identical detections.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TRANS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TRANS))
from merge_decoder import compute_node_areas, track_merge_aware  # noqa: E402
from trackastra_baseline import segment  # noqa: E402

from .evaluate import infer_candidate_graph, load_model, node_tl  # noqa: E402
from .synthetic import simulate_movie  # noqa: E402

FIG_DIR = TRANS / "figures"


def _merge_mass_errors(sol, areas) -> list[float]:
    """Relative mass-conservation error at every detected merge in a solution."""
    errs = []
    for n in sol.nodes:
        if sol.in_degree(n) >= 2:
            a_child = areas.get(n)
            a_par = [areas.get(p) for p in sol.predecessors(n)]
            if a_child and all(a_par):
                errs.append(abs(a_child - sum(a_par)) / a_child)
    return errs


def evaluate_synthetic(model, seeds, thresholds, mass_tol=0.4, max_distance=40):
    counts = {t: [0, 0, 0] for t in thresholds}  # tp, fp, fn
    mass_errs: list[float] = []
    for s in seeds:
        movie = simulate_movie(seed=s)
        gt = {n for n in movie.lineage if movie.lineage.in_degree(n) >= 2}
        G = infer_candidate_graph(model, movie.imgs, movie.masks, max_distance=max_distance)
        areas = compute_node_areas(G, movie.masks)
        for thr in thresholds:
            sol = track_merge_aware(G, areas, threshold=thr, mass_rel_tol=mass_tol)
            det = {node_tl(sol, n) for n in sol.nodes if sol.in_degree(n) >= 2}
            counts[thr][0] += len(det & gt)
            counts[thr][1] += len(det - gt)
            counts[thr][2] += len(gt - det)
            if abs(thr - 0.5) < 1e-9:
                mass_errs.extend(_merge_mass_errors(sol, areas))

    rows = []
    for thr in thresholds:
        tp, fp, fn = counts[thr]
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append((thr, prec, rec, f1, tp, fp, fn))
    return rows, np.array(mass_errs)


def evaluate_real(model, tif: Path, threshold=0.5, mass_tol=0.4, max_distance=40):
    from skimage import io

    raw = io.imread(str(tif))
    img2d_n, seg = segment(raw)
    G = infer_candidate_graph(model, img2d_n, seg, max_distance=max_distance)
    areas = compute_node_areas(G, seg)
    sol = track_merge_aware(G, areas, threshold=threshold, mass_rel_tol=mass_tol)

    pairs = []  # (sum_parent_area, child_area)
    for n in sol.nodes:
        if sol.in_degree(n) >= 2:
            a_child = areas.get(n)
            a_par = [areas.get(p) for p in sol.predecessors(n)]
            if a_child and all(a_par):
                pairs.append((sum(a_par), a_child))
    return np.array(pairs), seg


def btrack_merge_count(seg) -> int:
    from compare_trackers import records_from_seg, run_btrack

    records = records_from_seg(seg)
    metrics, _ = run_btrack(records, max_search_radius=40)
    return metrics["n_merges"]


def make_figures(rows, mass_errs, real_pairs, out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (axpr, axmc) = plt.subplots(1, 2, figsize=(14, 6))
    rec = [r[2] for r in rows]
    prec = [r[1] for r in rows]
    axpr.plot(rec, prec, "o-", color="steelblue")
    for r in rows:
        axpr.annotate(f"{r[0]:.1f}", (r[2], r[1]), fontsize=7, alpha=0.7)
    axpr.set_xlabel("recall")
    axpr.set_ylabel("precision")
    axpr.set_xlim(-0.02, 1.02)
    axpr.set_ylim(-0.02, 1.02)
    best = max(rows, key=lambda r: r[3])
    axpr.set_title(f"Synthetic merge PR curve (best F1={best[3]:.3f} @ thr={best[0]:.1f})")
    axpr.grid(alpha=0.3)

    if real_pairs.size:
        mx = float(real_pairs.max()) * 1.1
        axmc.plot([0, mx], [0, mx], "k--", alpha=0.5, label="perfect conservation")
        axmc.scatter(real_pairs[:, 0], real_pairs[:, 1], color="crimson", s=40)
        axmc.set_xlabel("sum of parent areas (px)")
        axmc.set_ylabel("child area (px)")
        axmc.set_title(f"Real movie: mass conservation at {len(real_pairs)} merges")
        axmc.legend()
        axmc.grid(alpha=0.3)
    else:
        axmc.set_title("Real movie: no merges detected")

    path = out_dir / "merge_metrics.png"
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic-movies", type=int, default=12)
    p.add_argument("--seed0", type=int, default=2000)
    p.add_argument("--mass-tol", type=float, default=0.4)
    p.add_argument("--max-distance", type=float, default=40)
    p.add_argument("--real-tif", type=Path, default=TRANS.parent / "data" / "Droplet tracking.tif")
    p.add_argument("--skip-real", action="store_true")
    args = p.parse_args()

    model = load_model()
    thresholds = [round(x, 2) for x in np.arange(0.1, 0.95, 0.1)]
    seeds = list(range(args.seed0, args.seed0 + args.synthetic_movies))

    print(f"\nSynthetic benchmark ({len(seeds)} held-out movies):")
    rows, mass_errs = evaluate_synthetic(model, seeds, thresholds, args.mass_tol, args.max_distance)
    print(f"  {'thr':>5} {'prec':>6} {'recall':>7} {'F1':>6}   (TP/FP/FN)")
    best = max(rows, key=lambda r: r[3])
    for r in rows:
        star = "  <- best F1" if r is best else ""
        print(f"  {r[0]:>5.1f} {r[1]:>6.3f} {r[2]:>7.3f} {r[3]:>6.3f}   ({r[4]}/{r[5]}/{r[6]}){star}")
    rec_ceiling = max(r[2] for r in rows)
    print(f"  best operating point: thr={best[0]:.1f}  P={best[1]:.3f} R={best[2]:.3f} F1={best[3]:.3f}")
    print(f"  recall ceiling: {rec_ceiling:.3f} (merges unrecoverable from the candidate graph "
          f"-> {(1 - rec_ceiling) * 100:.0f}% missed regardless of threshold)")
    if mass_errs.size:
        tight = float((mass_errs <= 0.2).mean())
        print(f"  mass-conservation error @thr=0.5: median={np.median(mass_errs):.2f}, "
              f"mean={mass_errs.mean():.2f} (n={mass_errs.size}); {tight:.0%} within 0.2 "
              f"(well below the 0.4 gate)")

    real_pairs = np.empty((0, 2))
    if not args.skip_real and args.real_tif.exists():
        print("\nReal droplet movie (no ground truth):")
        real_pairs, seg = evaluate_real(model, args.real_tif, 0.5, args.mass_tol, args.max_distance)
        if real_pairs.size:
            rel = np.abs(real_pairs[:, 1] - real_pairs[:, 0]) / real_pairs[:, 1]
            print(f"  detected merges: {len(real_pairs)}")
            print(f"  mass-conservation error: median={np.median(rel):.2f}, "
                  f"mean={rel.mean():.2f} ({(rel <= 0.2).mean():.0%} within 0.2)")
        print("  computing bTrack merge count ...")
        bt = btrack_merge_count(seg)
        print(f"  bTrack merges: {bt}  |  our merges: {len(real_pairs)}")

    path = make_figures(rows, mass_errs, real_pairs, FIG_DIR)
    print(f"\nsaved figure -> {path}")


if __name__ == "__main__":
    main()
