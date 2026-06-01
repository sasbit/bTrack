# How bTrack Processes Segmentation Data — Deep Dive

This document traces exactly what bTrack does with the segmentation stack we feed it, referencing the specific source files and line numbers so you can follow the logic yourself.

## Overview

The pipeline has three stages:

```
Labeled masks → Point objects → Tracklets → Optimized tracks
     (1)            (2)           (3)
```

1. **segmentation_to_objects**: converts pixel masks into (x, y, t) point detections
2. **tracker.track()**: links detections frame-by-frame using Kalman filter + Bayesian belief matrix
3. **tracker.optimise()**: stitches tracklets globally using integer linear programming

---

## Stage 1: Segmentation → Point Objects

**File:** `btrack/btrack/io/_localization.py`

We call:
```python
objects = segmentation_to_objects(segmentation_stack, properties=('area',))
```

### 1.1 Function entry (line 157-237)

The function `segmentation_to_objects` (line 157) accepts our `(62, 1024, 1024)` integer array. It creates a `NodeProcessor` (line 261) and wraps the input in a `SegmentationContainer` (line 269) that yields one frame at a time as `(frame_index, segmentation_slice, intensity_slice)`.

### 1.2 Per-frame processing: `NodeProcessor.__call__` (line 106-154)

For each frame, the processor does:

**Line 112** — Skip check: if `np.sum(segmentation) == 0`, the frame has no objects. Return empty dict. This is what happens on our artifact frames.

**Line 118** — Label check: `_is_unique` (line 27) tests whether the segmentation is already uniquely labeled. Since we used `scipy.ndimage.label`, each blob has a unique ID — so it uses our labels directly. If you passed a binary mask, it would call `skimage.measure.label` here to create unique IDs.

**Lines 119-123** — `regionprops` call:
```python
props = regionprops(labeled, intensity_image=intensity_image, ...)
```
This is the core measurement step. `regionprops` (from scikit-image) scans the labeled image and, for each unique integer label, computes properties of that region. It returns a list of `RegionProperties` objects, one per blob. Each has attributes like `.centroid`, `.area`, `.mean_intensity`, `.solidity`, etc.

**Lines 130-132** — Centroid extraction:
```python
centroids = list(
    zip(*[getattr(props[idx], self.centroid_type) for idx in range(num_nodes)])
)[::-1]
```
For each blob, reads the `.centroid` attribute (a tuple like `(row, col)` = `(y, x)`). The `[::-1]` reverses the order to `(x, y)` since bTrack uses x-first convention.

**Lines 135-138** — Coordinate dictionary:
```python
coords = {
    centroid_dims[dim]: np.asarray(centroids[dim]) * scale[::-1][dim]
    for dim in range(len(centroids))
}
```
Builds `{"x": [512.4, 200.1, ...], "y": [301.7, 800.2, ...]}`. The scale multiplier is `1.0` by default.

**Line 140** — Combine with timestamps:
```python
nodes = {"t": [frame] * num_nodes} | coords
```
Every object in this frame gets the same timestamp. The `|` merges the dicts.

**Lines 141-144** — Attach properties:
```python
for img_prop in self.img_props:
    nodes[img_prop] = [getattr(props[idx], img_prop) for idx in range(num_nodes)]
```
For us, this adds `"area": [150, 200, 87, ...]` to the dict.

### 1.3 Concatenation and object creation (lines 277-305)

All per-frame dicts are merged via `_concat_nodes` (line 32), which concatenates the numpy arrays. The result is one big dict like:
```python
{
    "t":    [0, 0, 0, ..., 1, 1, ..., 61, 61],
    "x":    [512.4, 200.1, ..., 510.2, ...],
    "y":    [301.7, 800.2, ..., 303.1, ...],
    "area": [150, 200, ..., 148, ...],
}
```

**Line 300** — This dict is passed to `localizations_to_objects(nodes)` (imported from `btrack/btrack/io/utils.py`), which converts each row into a `PyTrackObject` instance.

### 1.4 The PyTrackObject struct

**File:** `btrack/btrack/btypes.py`, lines 45-101

This is a `ctypes.Structure` — a Python object backed by C-compatible memory, so it can be passed directly to the C++ engine without copying. Its fields:

```python
_fields_ = [
    ("ID",         c_long),     # unique identifier
    ("x",          c_double),   # centroid x
    ("y",          c_double),   # centroid y
    ("z",          c_double),   # centroid z (0.0 for 2D)
    ("t",          c_uint),     # frame number
    ("dummy",      c_bool),     # False for real detections
    ("states",     c_uint),     # number of possible labels
    ("label",      c_int),      # classification label
    ("n_features", c_int),      # feature vector length
    ("features",   POINTER(c_double)),  # pointer to feature array
]
```

Plus a Python-side `._properties` dict that stores metadata like `{'area': 150}`.

**At this point, the pixel masks are gone forever.** bTrack only has 1,757 points with (t, x, y) coordinates and metadata.

---

## Stage 2: Frame-by-Frame Tracking

**Python side:** `btrack/btrack/core.py`
**C++ side:** `btrack/btrack/src/tracker.cc`

### 2.1 Appending objects: `tracker.append()` (core.py, line 382)

```python
tracker.append(objects)
```

For each `PyTrackObject` (line 396-407):
1. **Line 400**: Assigns a unique `ID` (0, 1, 2, ...)
2. **Line 404**: `obj.set_features(self.configuration.features)` — if feature names are configured, extracts those values from `obj.properties` into a contiguous C array. In our case, `features=[]` so this is a no-op.
3. **Line 407**: `self._lib.append(self._engine, obj)` — passes the ctypes struct to the C++ engine

On the C++ side (tracker.cc, line 129), `append` creates a `TrackObject` shared pointer, updates the imaging volume bounds, and stores the object in the `TrackManager`.

### 2.2 The tracking loop: `tracker.track()` (core.py, line 424)

```python
tracker.track()
```

**Line 454-457** — Sets which update features to use. In our config, only `MOTION` is enabled (no visual features).

**Line 459** — Calls `self.step()` which calls `self._lib.step(self._engine, n_steps)` — this enters the C++ tracking loop.

### 2.3 C++ step function (tracker.cc, line 252)

This is where the actual tracking happens. For each frame:

#### 2.3a Initialization (line 166-249)

On the first call, `initialise()` runs:
- **Line 195**: Sorts all objects by frame number
- **Lines 230-239**: Creates a new `Tracklet` for every object in the first frame. Each tracklet gets its own Kalman filter, initialized from the motion model matrices (A, H, P, Q, R).

#### 2.3b Per-frame loop (lines 276-382)

**Line 278** — `update_active()` (line 394): Iterates over all tracks. A track is **active** if it hasn't been lost for more than `max_lost` frames and its last position is inside the imaging volume. Active tracks go into the `active` list.

**Lines 286-297** — Collects all new objects in the current frame into `new_objects`.

**Lines 303-313** — Empty frame handling: If `new_objects` is empty (no detections this frame), every active track gets a dummy object appended via `append_dummy`. The Kalman filter predicts where the object should be, and that prediction becomes the dummy's position. **This is what happens on our artifact frames 35-37.**

**Lines 316-319** — Belief matrix creation:
```cpp
Eigen::Matrix<double, Dynamic, Dynamic> belief;
belief.setZero(n_obs + 1, n_active);
```
The belief matrix has dimensions `(n_observations + 1) × n_active_tracks`. The extra row (+1) represents the "lost" hypothesis — the probability that a track has no matching observation in this frame.

#### 2.3c Bayesian belief update: `cost_EXACT` (tracker.cc, line 479)

This builds the belief matrix. For each (track, observation) pair:

**Line 486** — Uniform prior: `1 / (n_objects + 1)`. Every observation starts with equal probability of being linked to this track, including the "lost" outcome.

**Line 507** — Calls the probability update function:
```cpp
double prob_assign = (this->*m_update_fn)(active[trk], new_objects[obj]);
```

For motion updates, this calls `prob_update_motion` (line 434).

#### 2.3d Motion probability: `prob_update_motion` (tracker.cc, line 434)

```cpp
prob_assign = ProbabilityDensityFunctions::multivariate_erf(trk, obj, this->accuracy);
```

This calls into `btrack/btrack/src/pdf.cc`, line 46.

#### 2.3e The core probability calculation: `multivariate_erf` (pdf.cc, line 46)

This is the mathematical heart of bTrack. It answers: **"what is the probability that this observation came from this track?"**

```cpp
Prediction p = trk->predict();       // Kalman filter prediction
Eigen::Vector3d x = obj->position(); // observed position

double phi = 1.;
for (unsigned int axis = 0; axis < 3; axis++) {
    std_x = std::sqrt(p.covar(axis, axis));  // prediction uncertainty
    d_x = x(axis) - p.mu(axis);             // distance from prediction

    phi_x = std::erf((d_x + accuracy) / (std_x * sqrt(2)))
          - std::erf((d_x - accuracy) / (std_x * sqrt(2)));

    phi *= 0.5 * phi_x;  // joint probability across axes
}
```

Step by step:
1. `trk->predict()` runs the Kalman filter forward: `x_predicted = A * x_current`, `P_predicted = A * P * A^T + Q`. Returns the predicted position (`p.mu`) and uncertainty (`p.covar`).
2. For each spatial axis (x, y, z), computes the probability that the observation falls within `±accuracy` of the prediction, given the Gaussian uncertainty. This uses the **error function** (`erf`), which is the integral of the Gaussian distribution.
3. Multiplies the per-axis probabilities together (assumes independence), giving a joint probability.

**In plain terms**: if the Kalman filter predicted the droplet would be at (500, 300) with uncertainty σ=(5, 5), and we observe a detection at (502, 301), then `d_x = 2, d_y = 1`, which is well within the uncertainty — high probability. If the detection is at (550, 400), `d_x = 50, d_y = 100`, far outside the uncertainty — near-zero probability.

#### 2.3f Bayesian update (bayes.cc, line 21)

Back in `cost_EXACT` (tracker.cc, line 512-513), the raw probability is fed into a Bayesian update:

```cpp
std::tie(safe_update, posterior) =
    BayesianUpdateFunctions::safe_bayesian_update(
        prior_assign, prob_assign, prob_not_assign);
```

In `btrack/btrack/src/bayes.cc`, line 21:

```cpp
double PrDP = prob_assign * safe_prior_assign + prob_not_assign * (1.0 - prob_assign);
double posterior = (prob_assign * (safe_prior_assign / PrDP));
double update = (1.0 + (safe_prior_assign - posterior) / inv_prior_assign);
```

This is Bayes' theorem applied to the assignment problem. `PrDP` is the total evidence (likelihood of the data under both hypotheses). The posterior balances the motion likelihood (`prob_assign`) against the prior probability of not assigning (`prob_not_assign`, default 0.1).

The `update` factor adjusts all other entries in the belief column so they sum correctly — when one observation becomes more likely, the others become less likely.

#### 2.3g Linking: `link()` (tracker.cc, line 630)

After the belief matrix is fully computed:

**Lines 644-668** — For each track, find the observation with the highest posterior probability:
```cpp
double prob = belief.col(trk).maxCoeff(&best_object);
```
If the best match is the "lost" row (`best_object == n_objects`), the track gets a dummy object appended.

**Lines 672-746** — Resolve conflicts. Multiple tracks might want the same observation. bTrack uses a `HypothesisMap` to detect these conflicts:
- **One track → one object** (line 676): Direct assignment. The observation is appended to the track, and the Kalman filter updates with the new measurement.
- **Multiple tracks → one object** (line 711): Conflict. The track with the highest probability wins. The others get dummies.
- **No tracks → one object** (line 703): New tracklet is created:
  ```cpp
  TrackletPtr trk = std::make_shared<Tracklet>(
      get_new_ID(), new_objects[obj], max_lost, this->motion_model);
  ```

**Lines 748-754** — Any track that wasn't matched (still in `not_used`) gets a dummy.

### 2.4 After tracking

After processing all 62 frames, `tracker.track()` produced **178 tracklets** — short sequences of linked objects. Each tracklet is a continuous sequence where every frame has either a real detection or a dummy.

---

## Stage 3: Global Optimization

**Python side:** `btrack/btrack/core.py` line 512, `btrack/btrack/optimise/optimiser.py`
**C++ side:** `btrack/btrack/src/hypothesis.cc`

```python
tracker.optimise()
```

### 3.1 Hypothesis generation (core.py, line 537)

```python
hypotheses = self.hypotheses()
```

This calls `self._lib.create_hypotheses(self._engine, ...)` (line 498) which enters the C++ hypothesis engine (`btrack/btrack/src/hypothesis.cc`). It generates candidate explanations for each tracklet:

| Hypothesis | Meaning | How it's scored |
|---|---|---|
| `P_FP` | Tracklet is a false positive | Based on `segmentation_miss_rate` |
| `P_init` | Tracklet starts legitimately | `exp(-distance_to_border / lambda_dist)` × `exp(-time_from_start / lambda_time)` |
| `P_term` | Tracklet ends legitimately | Same formula for end time/border |
| `P_link` | Two tracklets are the same object | `exp(-gap_distance / lambda_link)` |
| `P_branch` | Tracklet divided from another | `exp(-gap_distance / lambda_branch)` |
| `P_dead` | Object died (apoptosis) | Based on `apoptosis_rate` and `apop_thresh` |

Each hypothesis gets a **log-likelihood score**. In our run, 636 hypotheses were generated for 178 tracklets.

### 3.2 Integer Linear Programming (optimiser.py, line 114)

The optimizer formulates the problem as: **find the binary assignment of hypotheses that maximizes total log-likelihood, subject to the constraint that each tracklet gets exactly one initialization fate and one termination fate.**

**Lines 133-137** — Setup:
```python
n_hypotheses = len(self.hypotheses)
N = max(int(h.ID) for h in self.hypotheses)
A = spmatrix([], [], [], (2 * N, n_hypotheses), "d")  # constraints matrix
rho = matrix(0.0, (n_hypotheses, 1), "d")             # scores vector
```

The constraints matrix `A` has `2N` rows (N for termination constraints, N for initialization constraints) and `n_hypotheses` columns. Each column is a hypothesis. Each row enforces that exactly one hypothesis is selected for each track's beginning and end.

**Lines 142-199** — Fills the matrix:
- A `FALSE_POSITIVE` hypothesis gets entries in both halves (it explains both the start and end of the tracklet).
- An `INIT` hypothesis gets an entry only in the initialization half.
- A `TERM` hypothesis gets an entry only in the termination half.
- A `LINK` hypothesis gets a termination entry for the source track and an initialization entry for the target track (because it explains how one track ends and the next begins).
- A `DIVIDE` hypothesis gets a termination entry for the parent and initialization entries for both children.

**Line 214** — Solve:
```python
status, x = ilp(-rho, -G, h, A, b, Ix, B, options=self.options)
```

This calls GLPK (GNU Linear Programming Kit) via `cvxopt`. The `-rho` negation converts maximization to minimization. `B = set(range(n_hypotheses))` makes all variables binary (0 or 1). `A * x = b` with `b` all ones enforces that exactly one hypothesis is selected per constraint row.

GLPK uses branch-and-bound with LP relaxation to find the globally optimal binary solution. In our run, this took milliseconds.

**Line 222** — Extract results:
```python
results = [i for i, h in enumerate(self.hypotheses) if x[i] > 0]
```

### 3.3 Merging tracks (core.py, line 573-575)

```python
h_array = np.array(selected_hypotheses, dtype=np.uint32)
self._lib.merge(self._engine, h_array, len(selected_hypotheses))
```

The selected hypothesis indices are sent back to C++, which:
- **Merges** tracklets labeled `LINK` (concatenates their object lists)
- **Removes** tracklets labeled `FALSE_POSITIVE`
- **Assigns parent/child** relationships for `DIVIDE` hypotheses
- **Renumbers** all remaining tracks
- **Sets fates** on each tracklet

### 3.4 Retrieving results (core.py, line 248-251, 580-638)

```python
tracks = tracker.tracks
```

The `tracks` property (line 248) calls `self[i]` for each track index. The `__getitem__` method (line 580) retrieves from C++:
- **Line 590**: Object reference IDs
- **Line 591**: Child track IDs
- **Line 592**: Parent track ID
- **Line 593**: Track fate (`Fates` enum)

**Lines 605-613** — Builds the `Tracklet` object:
```python
for r in refs:
    if r < 0:
        dummy = dummies.pop(0)    # negative ID = dummy object
        track.append(dummy)
    else:
        track.append(self._objects[r])  # positive ID = real detection
```

Negative reference IDs point to dummy objects (inserted by the tracker when no observation was linked). Positive IDs index back into the original `self._objects` list — the same `PyTrackObject` instances we created from the segmentation.

The final `Tracklet` (defined at `btrack/btrack/btypes.py`, line 278) wraps this list and provides convenient accessors: `.x`, `.y`, `.t`, `.dummy`, `.fate`, `.parent`, `.children`, etc.

---

## What Our Run Produced

| Stage | Input | Output |
|---|---|---|
| segmentation_to_objects | 1,757 labeled blobs across 62 frames | 1,757 `PyTrackObject` instances |
| tracker.track() | 1,757 objects | 178 tracklets + 27 dummy objects |
| tracker.optimise() | 178 tracklets, 636 hypotheses | 140 final tracks |

Optimization decisions:
- 48 tracklets → `FALSE_POSITIVE` (removed)
- 38 pairs → `LINK` (stitched into longer tracks)
- 6 events → `DIVIDE` (cell/droplet division)
- 73 tracklets → `TERMINATE_LAZY` (ended mid-movie)
- 13 tracklets → `TERMINATE_BACK` (still present at last frame)

---

## File Reference

| What | File | Key lines |
|---|---|---|
| Segmentation → objects | `btrack/io/_localization.py` | 106-154 (per-frame), 157-305 (main function) |
| PyTrackObject struct | `btrack/btypes.py` | 45-101 (fields), 124-144 (set_features) |
| Tracklet class | `btrack/btypes.py` | 278-561 |
| BayesianTracker class | `btrack/core.py` | 23-638 |
| append() | `btrack/core.py` | 382-410 |
| track() | `btrack/core.py` | 424-484 |
| optimise() | `btrack/core.py` | 512-578 |
| C++ tracker step loop | `btrack/src/tracker.cc` | 252-392 |
| C++ initialization | `btrack/src/tracker.cc` | 166-249 |
| C++ belief matrix (EXACT) | `btrack/src/tracker.cc` | 479-533 |
| C++ linking | `btrack/src/tracker.cc` | 630-766 |
| C++ motion probability | `btrack/src/tracker.cc` | 434-469 |
| Multivariate erf (core math) | `btrack/src/pdf.cc` | 46-71 |
| Bayesian update | `btrack/src/bayes.cc` | 21-31 |
| HMM object model | `btrack/src/inference.cc` | 19-61 |
| Python optimizer (ILP) | `btrack/optimise/optimiser.py` | 45-225 |
| C++ hypothesis generation | `btrack/src/hypothesis.cc` | (generates P_FP, P_init, P_term, P_link, P_branch) |
