# Transformer-based tracking experiments

These scripts compare the droplet tracker (bTrack) with a transformer tracker
(Trackastra), and extend Trackastra with a merge-capable model trained on
synthetic data. bTrack handles merges through its global optimizer; the
pretrained Trackastra model cannot, because its `quiet_softmax` output makes
candidate parents compete and drives the second-parent affinity to zero. The
training code switches the output to an elementwise sigmoid and supervises it
with synthetic movies that contain merges.

## Setup

From the repository root:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

- Place the dataset at `data/Droplet tracking.tif` (shared out-of-band).
- The bTrack comparison needs the compiled C++ core: `cd btrack && ./build.sh`.
- Pretrained Trackastra weights download automatically on first run.

## Files

- `trackastra_baseline.py` — run pretrained Trackastra (general_2d) on the movie
  and report track / division / merge counts. `--napari` opens a viewer.
- `compare_trackers.py` — run bTrack and Trackastra on the same detections and
  report both. `--max-distance` sets the linking radius for both.
- `merge_decoder.py` — a decoder over Trackastra's candidate graph that allows a
  second parent when mass conservation supports it, used to check whether the
  pretrained affinities already encode merges.
- `merge_training/`
  - `synthetic.py` — synthetic droplet movies with merge / division events,
    image noise, spurious detections, and near-miss events.
  - `dataset.py` — turns the movies into Trackastra training samples with
    merge-capable association matrices.
  - `train_merge.py` — trains the merge-capable model, warm-started from the
    pretrained weights, and writes it to `merge_training/model_merge/`.
  - `evaluate.py` — merge recall / precision on held-out synthetic movies and on
    the real movie. `--napari` opens a viewer of the real-movie result.
  - `metrics.py` — threshold sweep (precision / recall / F1), mass-conservation
    error, and a comparison against bTrack; writes `figures/merge_metrics.png`.
- `figures/` — output plots.

## Running

```bash
# baselines and comparison (use pretrained weights)
python transformer/trackastra_baseline.py
python transformer/compare_trackers.py
python transformer/merge_decoder.py

# train the merge-capable model, then evaluate
python -m transformer.merge_training.train_merge
python -m transformer.merge_training.evaluate
python -m transformer.merge_training.metrics
```

## Reproducibility notes

- The trained model (`merge_training/model_merge/`) is gitignored. Run
  `train_merge.py` once to regenerate it before `evaluate.py` / `metrics.py`.
- Synthetic movies are generated from fixed seeds, so results are reproducible.
- The cloned upstream Trackastra source (`external/`) is gitignored and is not
  needed at runtime; the scripts use the installed `trackastra` package.

## Results

On the same detections from the real movie (linking radius 40 px):

| metric | bTrack | pretrained Trackastra |
|---|---|---|
| tracks | 493 | 474 |
| divisions | 49 | 40 |
| merges | 25 | 0 |

After training on synthetic data with merges, the second-parent affinity rises
from ~0.17 to ~1.0. On held-out synthetic movies the merge detector reaches
F1 0.87 (recall 0.90) with mass-conservation error ~0.08. On the real movie it
recovers 8 merges; these are more marginal (mass-conservation error ~0.30) and
the count is below bTrack's 25. The real movie has no ground truth, so the
real-data numbers are indicative rather than validated.
