"""Dataset turning synthetic movies into Trackastra training samples.

Each sample matches the format of ``CTCData._getitem_wrfeat``:
    features     (N, 7)   wrfeat features
    coords       (N, 3)   (time, y, x)
    assoc_matrix (N, N)   ground-truth associations, including merges
    timepoints   (N,)     absolute frame index
    labels       (N,)     per-frame mask label

The association matrix marks every (ancestor, descendant) pair within the
window. Because the lineage allows two parents per child, a merge shows up as a
child column with two incoming 1s.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import torch
from torch.utils.data import Dataset

from trackastra.data import collate_sequence_padding
from trackastra.data.wrfeat import build_windows, get_features

from .synthetic import Movie, simulate_movie


def window_assoc_matrix(labels, timepoints, lineage: nx.DiGraph) -> np.ndarray:
    """Ancestor/descendant association matrix for the detections in a window.

    Merges are represented natively: a merge-child has two ancestors in the
    previous frame, so its column (and row) carries two 1s.
    """
    nodes = [(int(t), int(l)) for t, l in zip(timepoints, labels)]
    n = len(nodes)
    idx_of = {node: i for i, node in enumerate(nodes)}
    win = set(nodes)
    A = np.zeros((n, n), dtype=np.float32)
    for i, node in enumerate(nodes):
        if node not in lineage:
            continue
        for d in nx.descendants(lineage, node):
            if d in win:
                A[i, idx_of[d]] = 1.0
        for a in nx.ancestors(lineage, node):
            if a in win:
                A[i, idx_of[a]] = 1.0
    return A


def movie_to_samples(movie: Movie, window_size: int = 4) -> list[dict]:
    """Run Trackastra feature extraction and build per-window training samples."""
    feats = get_features(
        detections=movie.masks, imgs=movie.imgs, features="wrfeat", ndim=2,
        progbar_class=_NoProgbar,
    )
    windows = build_windows(feats, window_size=window_size, as_torch=True, progbar_class=_NoProgbar)

    samples = []
    for w in windows:
        labels = w["labels"].numpy()
        timepoints = w["timepoints"].numpy()
        A = window_assoc_matrix(labels, timepoints, movie.lineage)
        coords = torch.cat(
            [w["timepoints"].float().unsqueeze(1), w["coords"].float()], dim=1
        )
        samples.append(
            dict(
                features=w["features"].float(),
                coords=coords,
                assoc_matrix=torch.from_numpy(A),
                timepoints=w["timepoints"].long(),
                labels=w["labels"].long(),
            )
        )
    return samples


class _NoProgbar:
    """Silent stand-in for tqdm so feature extraction doesn't spam logs."""

    def __init__(self, iterable=None, *a, **k):
        self.iterable = iterable if iterable is not None else []

    def __iter__(self):
        return iter(self.iterable)

    def __call__(self, iterable=None, *a, **k):
        return iter(iterable if iterable is not None else [])

    def update(self, *a, **k):
        pass

    def close(self):
        pass


class SyntheticMergeDataset(Dataset):
    """Generates ``n_movies`` synthetic movies and exposes all their windows."""

    def __init__(
        self,
        n_movies: int = 40,
        window_size: int = 4,
        seed: int = 0,
        **movie_kwargs,
    ):
        self.samples: list[dict] = []
        self.total_merges = 0
        self.total_divisions = 0
        for k in range(n_movies):
            movie = simulate_movie(seed=seed + k, **movie_kwargs)
            self.total_merges += movie.n_merges
            self.total_divisions += movie.n_divisions
            self.samples.extend(movie_to_samples(movie, window_size=window_size))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        return self.samples[i]


def collate(batch):
    return collate_sequence_padding(batch)


if __name__ == "__main__":
    ds = SyntheticMergeDataset(n_movies=3, seed=0)
    print(f"dataset: {len(ds)} windows from 3 movies "
          f"(merges={ds.total_merges}, divisions={ds.total_divisions})")

    # Verify a merge shows up as a 2-parent column in some window's assoc matrix.
    found = 0
    for s in ds.samples:
        A = s["assoc_matrix"].numpy()
        tps = s["timepoints"].numpy()
        n = len(tps)
        for j in range(n):
            # incoming parents from the immediately previous frame
            parents = [
                i for i in range(n)
                if A[i, j] > 0 and tps[i] == tps[j] - 1
            ]
            if len(parents) >= 2:
                found += 1
                break
    print(f"windows containing a 2-parent (merge) association: {found}")

    b = collate([ds[i] for i in range(min(4, len(ds)))])
    print("batch keys:", list(b.keys()))
    for k in ("features", "coords", "assoc_matrix", "timepoints", "padding_mask"):
        print(f"  {k}: {tuple(b[k].shape)}")
