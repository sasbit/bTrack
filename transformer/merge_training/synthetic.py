"""Synthetic droplet movies with merge / division events.

Generates label-mask and intensity movies of Brownian droplets plus a
detection-level lineage graph (nodes ``(t, label)``, parent->child edges) that
includes merges (two parents into one child). Masks/images are passed through
Trackastra's ``get_features`` (wrfeat) so the features match the general_2d
model.

The generator adds background/intensity noise and PSF blur, spurious detections
(noise blobs absent from the lineage, i.e. negative examples), near-miss events
(two droplets approach but stay separate), heterogeneous per-droplet motion, and
droplet appearance/disappearance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from skimage.draw import disk
from skimage.filters import gaussian


@dataclass
class Droplet:
    x: float
    y: float
    area: float
    mobility: float          # per-droplet Brownian step std (px)
    node: tuple | None = None
    alive: bool = True


@dataclass
class Movie:
    imgs: np.ndarray
    masks: np.ndarray
    lineage: nx.DiGraph
    n_merges: int
    n_divisions: int
    events: list = field(default_factory=list)


def _radius(area: float) -> float:
    return max(2.0, float(np.sqrt(area / np.pi)))


def simulate_movie(
    n_frames: int = 24,
    size: int = 256,
    n_init: int = 26,
    base_area: float = 90.0,
    n_merges: int = 4,
    n_divisions: int = 3,
    n_near_miss: int = 3,
    n_noise: int = 12,
    bg_level: float = 0.08,
    bg_noise: float = 0.04,
    intensity_low: float = 0.5,
    intensity_high: float = 1.0,
    mobility_range: tuple[float, float] = (0.2, 8.0),
    blur_sigma: float = 1.0,
    p_disappear: float = 0.01,
    appear_rate: float = 0.4,
    seed: int | None = None,
) -> Movie:
    rng = np.random.default_rng(seed)
    margin = 20

    interior = np.arange(2, n_frames - 2)
    n_events = min(n_merges + n_divisions + n_near_miss, len(interior))
    chosen = rng.choice(interior, size=n_events, replace=False)
    rng.shuffle(chosen)
    merge_frames = set(chosen[:n_merges].tolist())
    division_frames = set(chosen[n_merges : n_merges + n_divisions].tolist())
    near_miss_frames = set(chosen[n_merges + n_divisions : n_merges + n_divisions + n_near_miss].tolist())

    def new_droplet(area=None) -> Droplet:
        return Droplet(
            x=rng.uniform(margin, size - margin),
            y=rng.uniform(margin, size - margin),
            area=area if area is not None else base_area * rng.uniform(0.7, 1.3),
            mobility=float(rng.uniform(*mobility_range)),
        )

    droplets = [new_droplet() for _ in range(n_init)]

    lineage = nx.DiGraph()
    imgs = np.zeros((n_frames, size, size), np.float32)
    masks = np.zeros((n_frames, size, size), np.int32)
    actual_merges = actual_divisions = 0
    events: list = []

    def render(t: int, dlist: list[Droplet]) -> None:
        # background noise
        frame = rng.normal(bg_level, bg_noise, (size, size)).astype(np.float32)
        for i, d in enumerate(dlist, start=1):
            d.node = (t, i)
            lineage.add_node(d.node, x=d.x, y=d.y, area=d.area)
            rr, cc = disk((d.y, d.x), _radius(d.area), shape=(size, size))
            masks[t, rr, cc] = i
            frame[rr, cc] = rng.uniform(intensity_low, intensity_high)
        # spurious false-positive detections (no lineage -> negative examples)
        base = len(dlist)
        for k in range(rng.poisson(n_noise)):
            ny, nx_ = rng.uniform(margin, size - margin, 2)
            rr, cc = disk((ny, nx_), _radius(base_area * rng.uniform(0.3, 0.8)), shape=(size, size))
            lbl = base + 1 + k
            masks[t, rr, cc] = lbl
            frame[rr, cc] = rng.uniform(intensity_low, intensity_high)
        if blur_sigma:
            frame = gaussian(frame, blur_sigma)
        imgs[t] = np.clip(frame, 0, 1)

    render(0, droplets)

    for t in range(1, n_frames):
        prev = [d for d in droplets if d.alive]
        for d in prev:
            d.x = float(np.clip(d.x + rng.normal(0, d.mobility), margin, size - margin))
            d.y = float(np.clip(d.y + rng.normal(0, d.mobility), margin, size - margin))

        new_droplets: list[Droplet] = []
        edges: list[tuple] = []
        consumed: set[int] = set()

        # --- Merge: two nearby droplets -> one child ---
        if t in merge_frames and len(prev) - len(consumed) >= 2:
            best = None
            for a in range(len(prev)):
                for b in range(a + 1, len(prev)):
                    if a in consumed or b in consumed:
                        continue
                    dist = (prev[a].x - prev[b].x) ** 2 + (prev[a].y - prev[b].y) ** 2
                    if best is None or dist < best[0]:
                        best = (dist, a, b)
            if best is not None:
                _, a, b = best
                pa, pb = prev[a], prev[b]
                child = Droplet(
                    x=(pa.x * pa.area + pb.x * pb.area) / (pa.area + pb.area),
                    y=(pa.y * pa.area + pb.y * pb.area) / (pa.area + pb.area),
                    area=pa.area + pb.area,
                    mobility=0.5 * (pa.mobility + pb.mobility),
                )
                new_droplets.append(child)
                ci = len(new_droplets)
                edges.append((pa.node, ci))
                edges.append((pb.node, ci))
                consumed.update({a, b})
                actual_merges += 1
                events.append((t, "merge", pa.node, pb.node))

        # --- Division: one droplet -> two children ---
        if t in division_frames:
            avail = [k for k in range(len(prev)) if k not in consumed]
            if avail:
                k = int(rng.choice(avail))
                p = prev[k]
                frac = rng.uniform(0.35, 0.65)
                for f, ddir in ((frac, 1), (1 - frac, -1)):
                    child = Droplet(
                        x=float(np.clip(p.x + ddir * 6, margin, size - margin)),
                        y=float(np.clip(p.y + ddir * 6, margin, size - margin)),
                        area=p.area * f,
                        mobility=p.mobility,
                    )
                    new_droplets.append(child)
                    edges.append((p.node, len(new_droplets)))
                consumed.add(k)
                actual_divisions += 1
                events.append((t, "division", p.node))

        # --- Near-miss hard negative: two droplets approach but stay separate ---
        if t in near_miss_frames:
            avail = [k for k in range(len(prev)) if k not in consumed]
            if len(avail) >= 2:
                a, b = rng.choice(avail, size=2, replace=False)
                pa, pb = prev[int(a)], prev[int(b)]
                mx, my = (pa.x + pb.x) / 2, (pa.y + pb.y) / 2
                gap = 1.2 * (_radius(pa.area) + _radius(pb.area))
                pa.x, pa.y = float(np.clip(mx - gap / 2, margin, size - margin)), float(my)
                pb.x, pb.y = float(np.clip(mx + gap / 2, margin, size - margin)), float(my)
                events.append((t, "near_miss", pa.node, pb.node))
                # NOT consumed: they continue as two separate tracks below.

        # --- Continuation (+ disappearance) ---
        for k, d in enumerate(prev):
            if k in consumed:
                continue
            if rng.random() < p_disappear:
                d.alive = False  # track terminates
                continue
            d.area = max(20.0, d.area + rng.normal(0, 3))
            new_droplets.append(d)
            edges.append((d.node, len(new_droplets)))

        # --- Appearance of new droplets (track init) ---
        for _ in range(rng.poisson(appear_rate)):
            new_droplets.append(new_droplet())

        droplets = new_droplets
        render(t, droplets)
        for parent_node, child_idx in edges:
            lineage.add_edge(parent_node, (t, child_idx))

    return Movie(
        imgs=imgs, masks=masks, lineage=lineage,
        n_merges=actual_merges, n_divisions=actual_divisions, events=events,
    )


if __name__ == "__main__":
    m = simulate_movie(seed=0)
    print(f"movie: imgs {m.imgs.shape}, masks {m.masks.shape}")
    print(f"  intensity range: [{m.imgs.min():.3f}, {m.imgs.max():.3f}] (noisy background)")
    print(f"  merges={m.n_merges}, divisions={m.n_divisions}, "
          f"near_miss={sum(1 for e in m.events if e[1] == 'near_miss')}")
    det_per_frame = [int(m.masks[t].max()) for t in range(m.masks.shape[0])]
    print(f"  detections/frame: min={min(det_per_frame)}, max={max(det_per_frame)}, "
          f"mean={np.mean(det_per_frame):.1f}")
    lineage_nodes = m.lineage.number_of_nodes()
    total_nodes = sum(det_per_frame)
    print(f"  lineage nodes (real): {lineage_nodes}; total detections (real+noise): {total_nodes}; "
          f"=> {total_nodes - lineage_nodes} false-positive detections")
    merge_children = [n for n in m.lineage if m.lineage.in_degree(n) >= 2]
    print(f"  merge-children (in>=2): {len(merge_children)}")
