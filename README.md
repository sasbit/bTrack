# Bachelorarbeit — Bayesian droplet tracking with a symmetric merge hypothesis

Code, documentation, and analysis pipeline for my Bachelor thesis. This project extends the open-source **bTrack** multi-object tracker [1] with a two-way **merge hypothesis** that is the time-reverse dual of the existing branching hypothesis, enabling the global track optimizer to
model droplet coalescence events.

## Layout

```
btrack/        Vendored fork of quantumjot/btrack (v0.7.0 baseline) with the
               merge-hypothesis implementation in src/hypothesis.cc.
notebooks/     segmentation.ipynb     — end-to-end segmentation + tracking + lineage analysis
               segmentation_comparison.ipynb — Otsu / Watershed / Random Walker comparison
               btrack_playground.ipynb       — scratch / exploration
scripts/       Headless reproductions of notebook diagnostics
                 dump_events.py        — print every accepted divide/merge with track IDs
                 run_filter_sweep.py   — sweep segmentation thresholds, save diagnostic plots
                 run_diagnostic.py     — detection-count drop-off across the movie
                 verify_revert.py      — sanity-check the strict-segmentation baseline
                 ...
docs/          Design notes, deep-dives, and the merge-hypothesis patch
                 merge_hypothesis.patch — diff vs pristine quantumjot/btrack
                 btrack_deep_dive.md    — algorithm walkthrough (Kalman, ILP, etc.)
                 btrack_architecture.md — code-level architecture reference
figures/       Diagnostic PNGs (filter sweeps, frame-dropoff plots, etc.)
transformer/   Transformer-tracking experiments: pretrained Trackastra baseline,
               bTrack vs Trackastra comparison, and a merge-capable model trained
               on synthetic data. See transformer/README.md.
data/          Gitignored — see "Data" below
```

## Data

`Droplet tracking.tif` (≈1 GB) is excluded from git. Place a copy at

```
data/Droplet tracking.tif
```

## Setup

```bash
# 1. create a fresh Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. compile the bTrack C++ core (only required on first checkout or after C++ edits)
cd btrack && ./build.sh && cd ..

# 3. open the main notebook
jupyter lab notebooks/segmentation.ipynb
```

## Reproducing the headline results

After step 3 above, restart the kernel and run all cells. The notebook produces:

- 1 757 detections (Otsu + property filter + temporal persistence),
- 144 tracks after global ILP optimisation,
- 10 divides + 6 merges, of which 3 form reciprocal split-merge cycles,
- a lineage forest with size/depth/branching-factor statistics.

The headless script `python scripts/dump_events.py` prints the same
event list as a plain table for napari traceability.

## Branches

- `main` — current consolidated state (vendored bTrack with the merge
  implementation already applied, analysis notebook with `P_merge` enabled).
- `feature/*` — proposed convention for follow-up work (e.g. a parameter sweep,
  N-way generalisation, alternative scoring functions). Open a PR into `main`.

## References

[1] Ulicna K, Vallardi G, Charras G, Lowe AR. *Automated deep lineage tree
analysis using a Bayesian single cell tracking approach.* Frontiers in
Computer Science (2021). doi:10.3389/fcomp.2021.734559.
[GitHub: quantumjot/btrack](https://github.com/quantumjot/btrack)
