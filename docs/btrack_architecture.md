# bTrack Architecture & Code Reading Guide

## Table of Contents

1. [What bTrack Does](#1-what-btrack-does)
2. [High-Level Architecture](#2-high-level-architecture)
3. [The Two-Phase Tracking Pipeline](#3-the-two-phase-tracking-pipeline)
4. [Component Deep Dive](#4-component-deep-dive)
5. [The Mathematical Model](#5-the-mathematical-model)
6. [Python ↔ C++ Boundary](#6-python--c-boundary)
7. [Data Flow End-to-End](#7-data-flow-end-to-end)
8. [File Map](#8-file-map)
9. [Learning Plan: How to Read the Code](#9-learning-plan-how-to-read-the-code)

---

## 1. What bTrack Does

bTrack is a Bayesian multi-object tracking library designed for cell biology. Given
a sequence of segmented frames (labeled masks or coordinate tables), it:

1. **Links detections across frames** into trajectories (tracklets) using a Kalman
   filter for motion prediction and Bayesian belief updates for assignment.
2. **Globally optimizes** the track graph by generating hypotheses (false positive,
   initialization, termination, linking, division, apoptosis) and solving an
   Integer Linear Program (ILP) to find the most likely global assignment, including
   cell division lineages.

The output is a set of tracks, each with coordinates over time, parent/child
relationships (lineage trees), and fate labels (e.g., divided, died, left the field
of view).

---

## 2. High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         Python Layer                                 │
│                                                                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────────────────┐  │
│  │  io/     │  │ config   │  │ models   │  │  optimise/          │  │
│  │          │  │          │  │          │  │  ├─ hypothesis.py    │  │
│  │ CSV,HDF5 │  │ Tracker  │  │ Motion   │  │  └─ optimiser.py    │  │
│  │ segment  │  │ Config   │  │ Object   │  │     (GLPK ILP)      │  │
│  │ → objects│  │ (JSON)   │  │ Hypoth.  │  │                     │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────────┬──────────┘  │
│       │              │             │                    │             │
│  ┌────┴──────────────┴─────────────┴────────────────────┴──────────┐  │
│  │                    core.py — BayesianTracker                    │  │
│  │  append() → track() → optimise() → export()                   │  │
│  └────────────────────────────┬────────────────────────────────────┘  │
│                               │                                      │
│  ┌────────────────────────────┴────────────────────────────────────┐  │
│  │              libwrapper.py  (ctypes bindings)                  │  │
│  └────────────────────────────┬────────────────────────────────────┘  │
│                               │ ctypes calls                         │
├───────────────────────────────┼──────────────────────────────────────┤
│                               │                                      │
│                      C++ Shared Library                              │
│                      (libtracker.so/.dylib)                          │
│                                                                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐ │
│  │interface │  │ wrapper  │  │ tracker  │  │ manager              │ │
│  │.cc       │→ │.cc       │→ │.cc       │  │.cc                   │ │
│  │extern "C"│  │Interface │  │Bayesian  │  │TrackManager          │ │
│  │  API     │  │Wrapper   │  │Tracker   │  │(storage, merge)      │ │
│  └──────────┘  └──────────┘  └─┬──┬─────┘  └──────────────────────┘ │
│                                │  │                                  │
│               ┌────────────────┘  └───────────────┐                  │
│               ▼                                   ▼                  │
│  ┌────────────────────┐              ┌────────────────────────────┐  │
│  │ motion.cc          │              │ hypothesis.cc              │  │
│  │ Kalman filter      │              │ HypothesisEngine           │  │
│  │ predict / update   │              │ FP/init/term/link/branch   │  │
│  └────────────────────┘              └────────────────────────────┘  │
│                                                                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐ │
│  │tracklet  │  │ bayes.cc │  │ pdf.cc   │  │ inference.cc         │ │
│  │.cc       │  │ Bayesian │  │ Gaussian │  │ ObjectModel (HMM)    │ │
│  │Tracklet  │  │ update   │  │ erf, cos │  │ forward pass         │ │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────────────┘ │
│                                                                      │
│  Eigen 3.x (vendored) — matrix/vector math                          │
└──────────────────────────────────────────────────────────────────────┘
```

**Key design decision**: Python and C++ are connected via **ctypes** against a
plain C ABI (`extern "C"` functions in `interface.cc`). There is no pybind11,
Cython, or SWIG. Shared structs (`PyTrackObject`, `PyTrackInfo`, `PyGraphEdge`,
`PyHypothesisParams`) are defined identically in both `types.h` / `hypothesis.h`
(C++) and `btypes.py` / `optimise/hypothesis.py` (Python) so that memory layouts
match.

---

## 3. The Two-Phase Tracking Pipeline

### Phase 1: Local Tracking (C++ — `tracker.cc`)

Frame-by-frame greedy linking using Bayesian belief updates and Kalman filtering.

```
For each frame t:
  1. Predict position of every active track using Kalman filter
  2. Build a belief matrix: (n_detections + 1) × n_active_tracks
     - Each column = one track
     - Each row = one detection (+ one "lost" row)
     - Entries = posterior probability of assignment
  3. For each track, take argmax → best detection or "lost"
  4. Resolve conflicts (multiple tracks claim same detection)
  5. Assign: matched → Kalman update; unmatched detection → new track;
     lost track → append dummy (predicted position)
  6. Tracks lost for > max_lost frames → deactivated
```

This phase produces **tracklet fragments** — short, locally optimal trajectories
that may be broken by occlusions, missed detections, or divisions.

### Phase 2: Global Optimization (C++ hypothesis generation + Python ILP)

Assembles fragments into globally consistent tracks with lineage.

```
  1. Generate hypotheses for each tracklet:
     - False positive (entire track is noise)
     - Initialization (track starts from outside FOV)
     - Termination (track ends by leaving FOV)
     - Apoptosis (track ends by cell death)
     - Link (track A continues as track B after a gap)
     - Division (track A splits into tracks B and C)
  2. Score each hypothesis with log-probability
  3. Solve ILP (GLPK via cvxopt): select hypotheses that maximize
     total log-likelihood subject to flow conservation constraints
  4. Apply solution: join linked tracks, set parent/child for divisions,
     mark fates, build lineage trees
```

---

## 4. Component Deep Dive

### 4.1 Data Types (`btypes.py` + `include/types.h`)

**`PyTrackObject`** — A single detection at one timepoint:
- `ID`, `x`, `y`, `z`, `t`, `dummy` (bool), `states`, `label`, `n_features`,
  `features` (pointer to double array)
- Python side adds a `properties` dict for arbitrary metadata
- `set_features(keys)` packs selected `properties` values into the `features`
  C-array for the C++ engine

**`Tracklet`** — A trajectory (sequence of `PyTrackObject`):
- `ID`, ordered list of objects (real + dummy)
- `parent`, `children`, `fate`, `root`, `generation` (set during optimization)
- Convenience: `x`, `y`, `z`, `t` arrays; `refs` (indices into global object list)
- Optional `kalman` dict with prediction/filter state history

**`ImagingVolume`** — 3D bounding box for the tracking region.

### 4.2 IO Layer (`io/`)

| File | What it does |
|------|-------------|
| `_localization.py` | Converts segmentation masks (T×Y×X or T×Z×Y×X numpy arrays) into `PyTrackObject` lists via `skimage.measure.regionprops`. Handles centroid computation, optional intensity weighting, extra properties, and multiprocessing. |
| `utils.py` | Converts numpy arrays, dicts, or pandas DataFrames into `PyTrackObject` lists. The universal entry point is `localizations_to_objects()`. |
| `importers.py` | `import_CSV` — reads CSV files with columns t, x, y, (z, label). |
| `hdf.py` | `HDF5FileHandler` — reads/writes the full btrack HDF5 schema (segmentation volumes, objects, tracks, LBEP tables, fates). |
| `exporters.py` | `export_CSV`, `export_LBEP`, `export_delegator` (routes by file extension). |

### 4.3 Configuration (`config.py` + `models.py`)

**`TrackerConfig`** (Pydantic model) bundles everything:
- `motion_model` → `MotionModel`: Kalman matrices A, H, P, Q, R, plus
  `accuracy`, `max_lost`, `prob_not_assign`
- `object_model` → `ObjectModel`: HMM transition/emission matrices for cell
  state classification (note: not fully wired in C++ in current codebase)
- `hypothesis_model` → `HypothesisModel`: which hypotheses to generate, distance
  and time thresholds, rate parameters (λ_link, λ_branch, etc.)
- `volume`, `max_search_radius`, `update_method` (EXACT/APPROXIMATE),
  `features`, `tracking_updates` (MOTION/VISUAL)

Configuration is typically loaded from JSON via `load_config()` or using
`btrack.datasets.cell_config()` / `particle_config()` (fetched via pooch from
GitHub).

### 4.4 The Core Orchestrator (`core.py` — `BayesianTracker`)

This is the main user-facing class. It:

1. **Creates** the C++ engine via `libwrapper.get_library()` + `new_interface()`
2. **Configures** it by pushing models, volume, and parameters into C++
3. **Appends** objects one by one through `lib.append(engine, obj)`
4. **Tracks** by calling `lib.step(engine, n)` in a loop until completion
5. **Optimizes** by calling `lib.create_hypotheses()` on the C++ side, then
   running `TrackOptimiser` (Python-side ILP), then `lib.merge()` to apply results
6. **Exports** tracks via properties (`tracks`, `refs`, `LBEP`) or file export

### 4.5 C++ Engine

#### `interface.cc` — The C API

`extern "C"` functions that Python calls through ctypes. Each takes an
`InterfaceWrapper*` handle. Examples: `new_interface`, `del_interface`, `append`,
`track`, `step`, `get_track`, `create_hypotheses`, `merge`.

#### `wrapper.cc` — `InterfaceWrapper`

Owns `BayesianTracker`, `TrackManager`, and `HypothesisEngine`. Wires them
together and delegates calls from the C API.

#### `tracker.cc` — `BayesianTracker`

The core algorithm:

- **`append`**: wraps each `PyTrackObject` into an internal `TrackObject`, stores
  it in `TrackManager`.
- **`initialise`**: on first frame, creates one `Tracklet` per detection, each
  with its own copy of the `MotionModel` (Kalman filter initialized to that
  detection's position).
- **`step`**: per-frame loop:
  - `update_active()` — deactivate tracks that left the volume or exceeded
    `max_lost`
  - Collect detections for the current frame
  - If no detections: all tracks get dummies (predicted positions)
  - If detections exist: build belief matrix, link, handle conflicts
- **`cost_EXACT` / `cost_APPROXIMATE`**: fill the belief matrix column-by-column.
  For each track, compute assignment probability to each detection using motion
  (Gaussian box integral) and/or visual (cosine similarity) likelihoods, then
  apply `safe_bayesian_update`.
- **`link`**: greedy assignment — each track's argmax, conflict resolution (best
  probability wins), unmatched detections start new tracks, unmatched tracks get
  dummies.

#### `motion.cc` — `MotionModel` (Kalman Filter)

Standard linear-Gaussian Kalman filter:
- **Predict**: x̂ = A·x, P = A·P·Aᵀ + Q
- **Update** (real observation): K = P·Hᵀ·(H·P·Hᵀ + R)⁻¹, x̂ += K·(z - H·x̂),
  P = (I - K·H)·P
- **Dummy** (no observation): prediction only, no measurement update

State dimension is configurable (set by the A matrix). The typical setup is a
6D constant-velocity model: state = [x, y, z, vx, vy, vz].

#### `tracklet.cc` — `Tracklet`

Each tracklet owns:
- An ordered list of `TrackObject` pointers
- Its own `MotionModel` instance
- Prediction method: returns last measured position + motion vector (not raw
  Kalman prediction), with 3×3 covariance block

#### `hypothesis.cc` — `HypothesisEngine`

Generates hypotheses for global optimization:
- Spatially hashes tracks into `HypercubeBin` for neighbor lookup
- For each track: false positive, initialization, termination, apoptosis
- For each pair of nearby tracks (forward in time): link hypothesis with
  exponential distance penalty
- For triplets (one parent, two children): division hypothesis with geometry
  and mitotic state scoring

#### `manager.cc` — `TrackManager`

Storage and bookkeeping:
- Holds all `TrackObject` nodes and `Tracklet` instances
- After ILP solution: `merge()` applies selected hypotheses — joins linked
  tracks, sets parent/child for divisions, marks fates, builds lineage trees
  via `build_trees()`

#### `bayes.cc` — Bayesian Update

`safe_bayesian_update`: given prior p(track→object), likelihood a, and
`prob_not_assign`:
- Computes posterior for the (track, object) pair
- Normalizes the entire column so probabilities stay consistent
- Handles numerical edge cases (clamping to ≥ 10⁻⁹⁹)

#### `pdf.cc` — Probability Distributions

- `multivariate_erf`: probability mass of a box (half-width = `accuracy`)
  centered on the observation, under the predicted Gaussian — product of
  per-axis erf integrals
- `cosine_similarity`: (cos(θ) + 1) / 2 between feature vectors

#### `inference.cc` — `ObjectModel` (HMM)

Forward algorithm on discrete cell-state labels. Present in codebase but
**not fully wired** into the live tracking loop in the current version.

### 4.6 Global Optimizer (`optimise/`)

**`hypothesis.py`**: Python-side ctypes structs (`PyHypothesisParams`,
`Hypothesis`) that match C++ layout. Defines `H_TYPES` enum for hypothesis
types.

**`optimiser.py`**: `TrackOptimiser` builds an ILP:
- One binary variable per hypothesis
- Objective: maximize sum of log-likelihoods
- Constraints: flow conservation — each track must have exactly one "entry"
  and one "exit" hypothesis selected (FP, init, term, link-in, link-out,
  division, etc.)
- Solved with `cvxopt.glpk.ilp`
- Returns indices of selected hypotheses

---

## 5. The Mathematical Model

### 5.1 Motion Model (Kalman Filter)

State vector (typical constant-velocity): **x** = [x, y, z, vₓ, vᵧ, v_z]ᵀ

```
Predict:    x̂ₖ|ₖ₋₁ = A · x̂ₖ₋₁|ₖ₋₁
            Pₖ|ₖ₋₁ = A · Pₖ₋₁|ₖ₋₁ · Aᵀ + Q

Update:     K = Pₖ|ₖ₋₁ · Hᵀ · (H · Pₖ|ₖ₋₁ · Hᵀ + R)⁻¹
            x̂ₖ|ₖ = x̂ₖ|ₖ₋₁ + K · (zₖ - H · x̂ₖ|ₖ₋₁)
            Pₖ|ₖ = (I - K · H) · Pₖ|ₖ₋₁
```

Where:
- A = state transition (e.g., 6×6 with dt in off-diagonal for velocity)
- H = observation matrix (3×6, extracts position from state)
- Q = process noise covariance
- R = measurement noise covariance
- P = state error covariance

### 5.2 Assignment Probability (Belief Matrix)

For each (detection, track) pair, the **motion likelihood** is computed as:

```
P(detection | track) = ∏ᵢ ½[erf((dᵢ + α) / (σᵢ√2)) - erf((dᵢ - α) / (σᵢ√2))]
```

Where:
- dᵢ = detection_position_i - predicted_position_i
- σᵢ = sqrt(predicted_covariance_ii)
- α = accuracy parameter (half-width of acceptance box)
- Product is over spatial dimensions (x, y, z)

This gives the probability that the detection falls within an `accuracy`-sized
box around the prediction, assuming a Gaussian predictive distribution.

An exponential decay factor is applied for tracks that have been "lost" for
multiple frames.

Optional **visual likelihood**: cosine similarity on feature vectors, rescaled
to [0, 1].

### 5.3 Bayesian Column Update

For each candidate detection processed:

```
PrDP = a · pᵢ + (1-a) · (1-pᵢ)
posterior_i = a · pᵢ / PrDP
update_factor = 1 + (pᵢ - posterior_i) / (1 - pᵢ)
```

- pᵢ = current prior for this (track, detection) pair
- a = likelihood from motion/visual model
- All other entries in the column are multiplied by `update_factor`
- Position i is set to `posterior_i`

This is **not** the Hungarian algorithm. It is a column-wise Bayesian
refinement followed by greedy argmax per track with conflict resolution.

### 5.4 Hypothesis Scores

Each hypothesis type has a log-probability formula:

| Hypothesis | Score (log-space) |
|-----------|-------------------|
| **False positive** | len(track) · log(segmentation_miss_rate) |
| **True positive** | log(1 - P_FP) |
| **Initialize** | exp(-distance_to_boundary / λ) with time penalty |
| **Terminate** | exp(-distance_to_boundary / λ) with time penalty |
| **Apoptosis** | apoptotic_frame_count vs apoptosis_rate threshold |
| **Link** | exp(-gap_distance · penalty / λ_link), metaphase/anaphase modifiers |
| **Division** | Geometry (angle between daughters) + mitotic state weights |

### 5.5 ILP Formulation

```
maximize    Σᵢ  ρᵢ · xᵢ       (ρᵢ = log-likelihood of hypothesis i)
subject to  flow conservation per track (exactly one entry + one exit)
            xᵢ ∈ {0, 1}
```

Solved via GLPK (GNU Linear Programming Kit) through cvxopt's Python bindings.

---

## 6. Python ↔ C++ Boundary

### How They Connect

```
Python (core.py)
    ↓ calls functions on
libwrapper.py  →  ctypes.cdll.LoadLibrary("libtracker.so")
    ↓ C function calls with C-compatible structs
interface.cc   →  extern "C" { new_interface(), append(), track(), ... }
    ↓ delegates to
wrapper.cc     →  InterfaceWrapper (owns Tracker + Manager + HypothesisEngine)
    ↓ uses
tracker.cc, manager.cc, etc.
```

### Shared Data Structures (must match exactly)

| C++ (`types.h`) | Python (`btypes.py`) |
|-----------------|---------------------|
| `PyTrackObject { long ID; double x,y,z; uint t; bool dummy; ... }` | `PyTrackObject(ctypes.Structure)` with `_fields_` |
| `PyTrackInfo { uint error; ... bool complete; }` | `PyTrackingInfo(ctypes.Structure)` |
| `PyGraphEdge { uint source, target; ... }` | `PyGraphEdge(ctypes.Structure)` |
| `PyHypothesisParams` (`hypothesis.h`) | `PyHypothesisParams` (`optimise/hypothesis.py`) |

### Function Binding Pattern

In `libwrapper.py`:
```python
lib = ctypes.cdll.LoadLibrary(BTRACK_LIB_PATH)
lib.new_interface.restype = ctypes.c_void_p
lib.append.argtypes = [ctypes.c_void_p, ctypes.POINTER(PyTrackObject)]
# ... etc for each exported C function
```

---

## 7. Data Flow End-to-End

```
Raw Data                 Python IO              Python Core           C++ Engine
─────────              ──────────              ────────────          ──────────

Segmentation    ──→  segmentation_to_objects()
masks (T×Y×X)        (regionprops → coords)
                            │
CSV file        ──→  import_CSV()              
                            │
HDF5 file       ──→  HDF5FileHandler           
                            │
numpy array     ──→  localizations_to_objects()
                            │
                     List[PyTrackObject]
                            │
                            ▼
                     BayesianTracker.append()  ──→  lib.append() ──→  TrackManager
                            │                                         stores objects
                            ▼
                     BayesianTracker.track()   ──→  lib.step()   ──→  BayesianTracker
                            │                                         Kalman predict
                            │                                         Build belief matrix
                            │                                         Greedy link
                            │                                         Create/extend/lose tracks
                            ▼
                     BayesianTracker.optimise()
                            │
                            ├──→  lib.create_hypotheses() ──→  HypothesisEngine
                            │                                   generates scored hypotheses
                            │
                            ├──→  TrackOptimiser (Python)
                            │     builds ILP, solves with GLPK
                            │     returns selected hypothesis indices
                            │
                            └──→  lib.merge() ──→  TrackManager.merge()
                                                   joins tracks, sets lineage
                                                   builds trees, assigns fates
                            │
                            ▼
                     tracker.tracks ──→  List[Tracklet]
                     tracker.export() ──→  CSV / HDF5
                     tracker.to_napari() ──→  napari visualization
```

---

## 8. File Map

### Python Package (`btrack/btrack/`)

| File | Purpose | Priority |
|------|---------|----------|
| `__init__.py` | Package entry, exports `BayesianTracker` | Skim |
| **`core.py`** | **Main orchestrator — `BayesianTracker` class** | **Read first** |
| **`btypes.py`** | **Data types: `PyTrackObject`, `Tracklet`, `ImagingVolume`** | **Read second** |
| `config.py` | `TrackerConfig` Pydantic model, JSON load/save | Read third |
| `models.py` | `MotionModel`, `ObjectModel`, `HypothesisModel` definitions | Read third |
| **`libwrapper.py`** | **ctypes bindings to C++ library** | **Read fourth** |
| `constants.py` | Enums (`Fates`, `States`, `BayesianUpdates`), defaults, paths | Reference |
| `utils.py` | Helpers: logging, model readers, napari conversion | Reference |
| `datasets.py` | Example data/config fetching via pooch | Reference |
| `io/__init__.py` | IO module public API | Skim |
| `io/_localization.py` | Segmentation masks → objects (regionprops) | Read when needed |
| `io/utils.py` | Array/dict → `PyTrackObject` conversion | Read when needed |
| `io/hdf.py` | HDF5 read/write | Reference |
| `io/importers.py` | CSV import | Reference |
| `io/exporters.py` | CSV/LBEP export | Reference |
| `optimise/hypothesis.py` | Hypothesis ctypes structs, types enum | Read fifth |
| **`optimise/optimiser.py`** | **ILP solver (GLPK) for global optimization** | **Read fifth** |

### C++ Source (`btrack/btrack/src/`)

| File | Purpose | Priority |
|------|---------|----------|
| **`interface.cc`** | **C API (`extern "C"` exports)** | **Read first** |
| `wrapper.cc` | `InterfaceWrapper` — owns tracker + manager | Read second |
| **`tracker.cc`** | **Core algorithm: belief matrix, linking, frame loop** | **Read carefully** |
| `motion.cc` | Kalman filter predict/update | Read third |
| `tracklet.cc` | Tracklet: append, predict, trim | Read third |
| `bayes.cc` | Bayesian update formula | Read fourth |
| `pdf.cc` | Gaussian erf integral, cosine similarity | Read fourth |
| `hypothesis.cc` | Hypothesis generation and scoring | Read fifth |
| `hyperbin.cc` | Spatial hashing for neighbor lookup | Reference |
| `manager.cc` | Track storage, merge, lineage tree building | Read sixth |
| `inference.cc` | HMM forward pass (partially wired) | Optional |

### C++ Headers (`btrack/btrack/include/`)

| File | Purpose |
|------|---------|
| `defs.h` | Constants, enums (`HypothesisType`, `TrackingError`, update modes) |
| `types.h` | Shared structs (`PyTrackObject`, `TrackObject`, `Prediction`, `ImagingVolume`) |
| `tracker.h` | `BayesianTracker` class declaration |
| `manager.h` | `TrackManager` class declaration |
| `motion.h` | `MotionModel` class (Kalman filter) |
| `tracklet.h` | `Tracklet` class |
| `hypothesis.h` | `Hypothesis`, `HypothesisEngine`, `PyHypothesisParams` |
| `wrapper.h` | `InterfaceWrapper` class |
| `bayes.h` | Bayesian update function declarations |
| `pdf.h` | PDF function declarations |
| `inference.h` | `ObjectModel` (HMM) class |
| `hyperbin.h` | `HypercubeBin`, `ObjectBin` spatial hashing |
| `belief.h` | CUDA prototype (not active) |
| `updates.h` | `UpdateFeatures` bitmask |

---

## 9. Learning Plan: How to Read the Code

### Phase 1: Understand the User API (~ 1-2 hours)

**Goal**: Know what bTrack does from a user's perspective before diving into
internals.

1. **Read the `segmentation.ipynb` notebook** in your project root
   - This shows the complete pipeline: load images → segment → track → analyze
   - Pay attention to: what functions are called and in what order
   - Note which configuration is loaded and what parameters are set

2. **Read `btrack/__init__.py`** (30 seconds)
   - Just see that `BayesianTracker` is the single public export

3. **Read `core.py` — but only the public methods first**
   - Read the class docstring
   - Read `configure()`, `append()`, `track()`, `optimise()`, `export()`
   - Read the `tracks` and `refs` properties
   - Skip internal/private methods for now
   - **Key question to answer**: "What is the sequence of calls a user makes?"

4. **Read `btypes.py` — the data types**
   - Focus on `PyTrackObject`: what fields does a detection have?
   - Focus on `Tracklet`: what does a completed track look like?
   - Understand `properties` and `set_features()` — how extra data is packed
     for C++

### Phase 2: Understand Configuration (~ 1 hour)

**Goal**: Know what knobs control the tracker.

5. **Read `models.py`**
   - `MotionModel`: what are A, H, P, Q, R? (Kalman matrices)
   - `ObjectModel`: HMM for cell states (transition, emission)
   - `HypothesisModel`: what hypotheses exist and what parameters control them?

6. **Read `config.py`**
   - `TrackerConfig`: how all pieces fit together
   - `load_config()`: how JSON configs become Python objects

7. **Look at a real config file**
   - Run `btrack.datasets.cell_config()` in Python to get the path, then read
     the JSON — see what actual matrices look like

### Phase 3: Understand Data Ingestion (~ 30 min)

**Goal**: Know how raw data becomes `PyTrackObject` instances.

8. **Read `io/utils.py`**
   - `localizations_to_objects()`: the universal converter
   - `objects_from_array()`, `objects_from_dict()`

9. **Read `io/_localization.py`** (if you use segmentation masks)
   - `segmentation_to_objects()`: regionprops pipeline
   - `NodeProcessor`: per-frame processing

### Phase 4: Understand the Python-C++ Bridge (~ 30 min)

**Goal**: Know exactly what crosses the language boundary.

10. **Read `constants.py`**
    - Find `BTRACK_LIB_PATH` — where the compiled library lives
    - Note all the enums — these mirror C++ enums in `defs.h`

11. **Read `libwrapper.py`**
    - See how the shared library is loaded
    - See every function's `argtypes` and `restype` — this is the complete C API
    - Match function names to what `core.py` calls

12. **Read `include/types.h`** (C++ header)
    - Compare `PyTrackObject` struct with the Python version in `btypes.py`
    - Understand `TrackObject` — the C++-internal wrapper

### Phase 5: Understand the C++ Tracking Engine (~ 2-3 hours)

**Goal**: Understand the core algorithm in detail. This is the hardest part.

13. **Read `include/defs.h`**
    - All compile-time constants, enums, and mode flags
    - Cross-reference with Python `constants.py`

14. **Read `src/interface.cc`**
    - See every exported function — this is the contract between Python and C++
    - Note how `InterfaceWrapper*` is passed as a void pointer

15. **Read `src/wrapper.cc`**
    - See how `InterfaceWrapper` owns and wires together the components

16. **Read `include/motion.h` then `src/motion.cc`**
    - Understand the Kalman filter: `setup()`, `predict()`, `update()`
    - Note: `update()` with a dummy observation skips the measurement step

17. **Read `include/tracklet.h` then `src/tracklet.cc`**
    - How a tracklet stores objects and predictions
    - The `predict()` method (last position + motion vector, not raw Kalman)
    - `append()` vs `append_dummy()` — what happens to the filter in each case

18. **Read `include/tracker.h`** — the class declaration
    - Note the member variables: belief matrix, feature flags, parameters

19. **Read `src/tracker.cc`** — the core algorithm (read carefully)
    - `initialise()`: one tracklet per detection in frame 0
    - `step()`: the per-frame loop
    - `update_active()`: deactivation logic
    - `cost_EXACT()`: building the belief matrix (this is the heart)
    - `prob_update_motion()`: calling `multivariate_erf` from `pdf.cc`
    - `link()`: greedy assignment with conflict resolution
    - Trace through one frame mentally: "I have 3 tracks and 4 detections —
      what happens step by step?"

20. **Read `src/pdf.cc`**
    - `multivariate_erf`: the Gaussian box integral
    - `cosine_similarity`: visual feature matching

21. **Read `src/bayes.cc`**
    - The column-wise Bayesian update formula
    - Understand why this is different from Hungarian assignment

### Phase 6: Understand Global Optimization (~ 1-2 hours)

**Goal**: Know how track fragments become a globally consistent solution.

22. **Read `include/hypothesis.h`**
    - `Hypothesis` struct: what fields define a hypothesis?
    - `HypothesisEngine` class declaration
    - `PyHypothesisParams`: what parameters control hypothesis generation?

23. **Read `src/hypothesis.cc`**
    - `create()`: the main generation loop
    - Each `hypothesis_*` method: how is each type scored?
    - Pay attention to `P_link` and `P_branch` — the key scoring functions

24. **Read `optimise/hypothesis.py`** (Python side)
    - `H_TYPES`: the hypothesis type enum
    - Compare `PyHypothesisParams` with the C++ version

25. **Read `optimise/optimiser.py`**
    - `TrackOptimiser`: how the ILP is built
    - Objective function: negative log-likelihoods (minimization)
    - Constraints: flow conservation (one entry, one exit per track)
    - How GLPK is called via cvxopt

26. **Read `src/manager.cc`**
    - `merge()`: applying the ILP solution
    - `join_tracks()`: concatenating linked tracklets
    - `build_trees()`: assigning root, generation, parent, children

### Phase 7: Tie It All Together (~ 1 hour)

27. **Re-read `core.py` — now read ALL methods including private ones**
    - `_step()`, `_track()` internals
    - `_get_tracks()`: how Python reconstructs tracklets from C++ data
    - `optimise()`: the full sequence — hypotheses → ILP → merge
    - You should now understand every line

28. **Read the tests** (optional but valuable)
    - `tests/test_tracker.py`: see expected behavior
    - `tests/test_tracklets.py`: see how tracklets should behave
    - `tests/conftest.py`: see test fixtures and example data

---

### Recommended Reading Strategy

**Don't read linearly — follow the call graph.** Start from user code
(a notebook or `core.py`), and when you see a function call you don't
understand, jump to its definition. Keep a mental stack:

```
User notebook calls tracker.track()
  → core.py: track() calls self._step() in a loop
    → core.py: _step() calls lib.step(engine, n)
      → libwrapper.py: lib.step → C function "step"
        → interface.cc: step() calls wrapper->tracker.step()
          → tracker.cc: step() calls cost_EXACT() then link()
            → pdf.cc: multivariate_erf for each (detection, track) pair
            → bayes.cc: safe_bayesian_update for belief column
            → tracker.cc: link() does greedy assignment
```

**Take notes on these questions as you read**:

1. What is the state vector and how is it initialized?
2. How is the belief matrix constructed? What are its dimensions?
3. What exactly determines whether detection D is assigned to track T?
4. When does a new track start? When does a track end?
5. What happens to a track during frames where its object is not detected?
6. What hypotheses are generated and how is each one scored?
7. What do the ILP constraints enforce?
8. How does `merge()` physically combine two tracklets?
9. How is lineage (parent → children) established?
10. What parameters have the biggest impact on tracking quality?

---

### Quick Reference: Key Functions to Understand

| Function | File | Why it matters |
|----------|------|---------------|
| `BayesianTracker.track()` | `core.py` | Entry point to tracking |
| `BayesianTracker.optimise()` | `core.py` | Entry point to global opt |
| `localizations_to_objects()` | `io/utils.py` | All data enters here |
| `BayesianTracker::step()` | `tracker.cc` | Per-frame tracking loop |
| `cost_EXACT()` | `tracker.cc` | Belief matrix construction |
| `link()` | `tracker.cc` | Greedy assignment |
| `multivariate_erf()` | `pdf.cc` | Motion likelihood |
| `safe_bayesian_update()` | `bayes.cc` | Posterior computation |
| `MotionModel::predict()` | `motion.cc` | Kalman prediction step |
| `MotionModel::update()` | `motion.cc` | Kalman measurement update |
| `HypothesisEngine::create()` | `hypothesis.cc` | Hypothesis generation |
| `TrackOptimiser.__call__()` | `optimiser.py` | ILP solve |
| `TrackManager::merge()` | `manager.cc` | Apply optimization result |





### Findings
### core.py
- configure() pushes the Kalman matrices and parameters into C++
- append() sends raw detection objects to the C++ storage
- track() loops setep(), which calls C++ to do Kalman + belief matrix + linking per frame
- optimize() generates the hypotheses --> python solves the ILP --> C++ applies the solution
- Python resolves the C++ tracklets to the Python Tracklet class and returns it

Key takeaway: core.py, specifically the BayesianTracker class and its methods is the remote control for the C++ engine, not the tracking algorithm. The functions configure, drive and read results from the C++ engine. Every method doing real work delegates to self._lib.* which is a ctypes function call into the compiled C++ shared library (libtracker.so/libtracker.dylib).


### btypes.py
- class ImagingVolume(NamedTuple) is just a named tuple defining the tracking bounds of the tracking box, if z = None, tracking is in 2D
- class PyTrackObejct(ctypes.Structrues) is a ctyptes.Structure, a Python object whose memory layout exactly matches the C++ PyTrackObject struct in types.h. This is what crosses the language boundary.
- class Tracklet

### 
