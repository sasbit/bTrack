# bTrack Learning Guide 🔬
*A Structured Journey Through Bayesian Multi-Object Tracking*

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Theoretical Foundation](#2-theoretical-foundation)
3. [How bTrack Works: The Algorithm](#3-how-btrack-works-the-algorithm)
4. [Architecture & Code Structure](#4-architecture--code-structure)
5. [Key Components Deep Dive](#5-key-components-deep-dive)
6. [Learning Path](#6-learning-path)
7. [Practical Exercises](#7-practical-exercises)
8. [Further Resources](#8-further-resources)

---

## 1. Project Overview

### What is bTrack?

**bTrack** (Bayesian Tracker) is a Python library for **multi-object tracking** designed specifically for tracking cells in time-lapse microscopy data. It reconstructs trajectories of multiple objects moving through crowded fields over time.

### The Problem It Solves

Imagine watching a time-lapse video of cells under a microscope:
- Cells move, divide, and sometimes die
- Many cells overlap and move in complex patterns
- You need to:
  1. Identify which cell is which across frames
  2. Track their movements over time
  3. Determine cell lineages (parent-child relationships)
  4. Handle uncertainties (missed detections, false positives)

**This is extremely challenging because:**
- Cells look similar to each other
- They can move unpredictably
- Detection algorithms can miss cells or detect spurious objects
- Cell division creates branching trajectories

### The Solution

bTrack uses **Bayesian inference** and **probabilistic methods** to link observations across time frames, creating reliable tracks even in challenging conditions.

---

## 2. Theoretical Foundation

### 2.1 Core Concepts

#### Multi-Object Tracking (MOT)
The task of tracking multiple moving objects over time:
- **Input**: Detections (positions) of objects at each time frame
- **Output**: Trajectories showing which detections belong to the same object

#### Bayesian Inference
A statistical method that updates probabilities based on new evidence:
```
P(Hypothesis | Data) = P(Data | Hypothesis) × P(Hypothesis) / P(Data)
                        ↑                      ↑
                    Likelihood              Prior
```

In tracking context:
- **Hypothesis**: "Object A at time t is the same as object B at time t+1"
- **Prior**: What we expect based on previous motion
- **Likelihood**: How well the observation matches our prediction
- **Posterior**: Updated probability after seeing new data

#### Kalman Filter
A mathematical tool that:
1. **Predicts** where an object will be next based on its motion history
2. **Updates** predictions when new observations arrive
3. Estimates both position and **uncertainty** in the estimate

**Example**: If a cell has been moving right at 2 pixels/frame, the Kalman filter predicts it will be 2 pixels to the right in the next frame, with some uncertainty.

### 2.2 Key Tracking Challenges

1. **Data Association**: Which observation belongs to which track?
2. **Occlusions**: Objects hidden temporarily
3. **False Positives**: Spurious detections that aren't real objects
4. **False Negatives**: Missed detections
5. **Complex Events**: Cell division, cell death, cells entering/leaving field of view

### 2.3 Understanding Tracklets

**What is a Tracklet?**

A **tracklet** is a *short, reliable segment* of a track - think of it as a "mini-track" or "track fragment" that bTrack is highly confident about.

**Analogy: Following a Car Through Traffic**

Imagine you're watching cars from a helicopter:
- You can easily follow a car while it's driving straight on an empty highway (easy tracking)
- But when the car enters a complex intersection with many similar cars, you might lose track of which car is which
- A **tracklet** is the confident part: "I definitely followed this red sedan from mile marker 10 to mile marker 15"
- When you reach the complex intersection, you *stop* the tracklet rather than guess incorrectly

**In Cell Tracking Context:**

```
Frame:   0    1    2    3    4    5    6    7    8    9
Cell A:  •----•----•----•----X                        (tracklet stops - uncertain)
                                  
Cell B:                      •----•----•----•         (new tracklet starts)
Cell C:                      •----•----•----•         (new tracklet starts)
                             ↑
                        Cell division occurred?
                        Or is B the same as A?
                        bTrack makes tracklets, then decides later!
```

**Why Use Tracklets Instead of Complete Tracks?**

1. **Conservative linking**: Only link observations when you're confident
2. **Avoid propagating errors**: If you make a wrong link early, all future links will be wrong
3. **Handle complex events later**: Cell divisions, merges, and other ambiguous events are deferred
4. **Global view needed**: Some decisions require seeing the full context

**What Makes bTrack Stop a Tracklet?**

Tracklets end when there's uncertainty:
- Multiple possible objects to link to (ambiguous association)
- No nearby objects (potential cell death or leaving field of view)
- Observation quality is poor
- Just before complex events like cell division

**Example with Numbers:**

```python
# Imagine tracking 2 cells that get close together

Frame 0: Cell at (10, 20) → Tracklet #1 starts
Frame 1: Cell at (12, 22) → Added to Tracklet #1 (confident match)
Frame 2: Cell at (14, 24) → Added to Tracklet #1 (confident match)
Frame 3: Two cells at (16, 26) and (16, 28) → STOP Tracklet #1
         # Which cell is the original? Can't decide confidently!
         # Start Tracklet #2 at (16, 26)
         # Start Tracklet #3 at (16, 28)

# Later, global optimization decides:
# - Was this a cell division? (Tracklet #1 → Tracklet #2 + #3)
# - Or did a new cell appear? (Tracklet #1 → Tracklet #2, Tracklet #3 is new)
```

**Tracklets vs Final Tracks:**

| Aspect | Tracklet | Final Track |
|--------|----------|-------------|
| **Length** | Short (few frames) | Can span entire movie |
| **Confidence** | High - only links when sure | May include inferred links |
| **Events** | Stops before division/complex events | Includes full lineage with divisions |
| **Creation** | Stage 1 (local tracking) | Stage 2 (after global optimization) |
| **Purpose** | Building blocks | Final answer |

**Visual Example:**

```
Local Tracking Creates Tracklets:
═══════════════════════════════════
[t1]═══════    [t2]═══    [t3]═══════    [t4]══
   [t5]═════    [t6]════════    [t7]═════
      
Global Optimization Connects Them:
═══════════════════════════════════
[t1]═══════╗                  ┌═══[t4]══
           ║                  │
           ╠══[t2]═══════════╬══[t3]═══════
           ║                 │
[t5]═══════╝                 └═[t7]═════
   [t6]════════════════════════╝

Final result: Complete tracks with divisions!
```

### 2.4 The bTrack Approach

bTrack solves tracking in **two stages**:

#### Stage 1: Local Tracking → Build Tracklets
- Build reliable short track segments called **tracklets**
- Use Kalman filters to predict motion
- Use Bayesian belief matrix to link observations
- **Conservative strategy**: Only link when confident
- Stop tracklets when uncertain (e.g., before division)
- **Output**: Many short, reliable tracklets

#### Stage 2: Global Optimization → Connect Tracklets
- Generate hypotheses about tracklet relationships:
  - Should tracklet A and B be linked? (same cell before/after occlusion)
  - Does tracklet A divide into B and C? (cell division)
  - Is tracklet A a false positive? (spurious detection)
- Score each hypothesis based on spatial/temporal proximity
- Use integer programming to find globally optimal solution
- Considers all tracklets together (not just local decisions)
- **Output**: Complete tracks with lineages

**Why two stages?**
- Local tracking is fast and handles most cases well
- Global optimization resolves ambiguities and complex events
- Together they balance accuracy and computational efficiency
- Prevents early mistakes from cascading through entire tracks

---

## 3. How bTrack Works: The Algorithm

### 3.1 High-Level Pipeline

```
[Segmented Images] → [Object Detection] → [bTrack]
                                             ↓
                                    ┌────────┴────────┐
                                    │  Local Tracking │
                                    │   (Tracklets)   │
                                    └────────┬────────┘
                                             ↓
                                    ┌────────┴────────┐
                                    │ Global Optimize │
                                    │  (Hypotheses)   │
                                    └────────┬────────┘
                                             ↓
                                      [Final Tracks]
```

### 3.2 Detailed Algorithm Steps

#### Step 1: Input Preparation - Understanding PyTrackObject

**What is a PyTrackObject?**

A `PyTrackObject` represents **one detected cell (or object) at one specific moment in time**. It's the fundamental input unit to bTrack.

**The Complete Pipeline (Before bTrack):**

```
1. Time-lapse Microscopy     →  Raw images (frames over time)
                                 Frame 0: [image of cells]
                                 Frame 1: [image of cells]
                                 Frame 2: [image of cells]
                                 ...

2. Segmentation              →  Detect individual cells in each frame
   (Cellpose, StarDist, etc.)    Frame 0: "I see 3 cells at positions..."
                                 Frame 1: "I see 4 cells at positions..."
                                 
3. Convert to PyTrackObjects →  Create one object per detection
                                 PyTrackObject(t=0, x=10, y=20, ...)  ← Cell #1 at frame 0
                                 PyTrackObject(t=0, x=50, y=60, ...)  ← Cell #2 at frame 0
                                 PyTrackObject(t=1, x=12, y=22, ...)  ← Cell ?? at frame 1
                                 
4. bTrack (this is where      →  Figure out which objects are the same cell!
   tracking happens!)             "The cell at (10,20) in frame 0 is the same as 
                                   the cell at (12,22) in frame 1"
```

**Visual Example:**

Imagine you have microscopy video of cells:

**Frame 0 (t=0):**
```
┌─────────────────┐
│                 │
│    🔴          │  ← Cell detected at (10, 20)
│                 │
│         🔵     │  ← Cell detected at (50, 60)
│                 │
└─────────────────┘
```

This becomes two PyTrackObjects:
```python
objects = [
    PyTrackObject(t=0, x=10, y=20, z=0),  # The red cell
    PyTrackObject(t=0, x=50, y=60, z=0),  # The blue cell
]
```

**Frame 1 (t=1):**
```
┌─────────────────┐
│                 │
│      🔴        │  ← Cell at (12, 22) - moved slightly!
│                 │
│          🔵    │  ← Cell at (52, 62) - moved slightly!
│     🟢         │  ← New cell at (15, 40) - appeared!
└─────────────────┘
```

This adds three more PyTrackObjects:
```python
objects.extend([
    PyTrackObject(t=1, x=12, y=22, z=0),  # A cell (which one?)
    PyTrackObject(t=1, x=52, y=62, z=0),  # A cell (which one?)
    PyTrackObject(t=1, x=15, y=40, z=0),  # A cell (which one?)
])
```

**The Challenge:** At this point, you have detections but **no identity**. You don't know:
- Which frame 1 cell is the same as which frame 0 cell?
- Did a new cell appear, or divide?
- Did a cell disappear?

**bTrack's job:** Link these anonymous detections into meaningful tracks!

**PyTrackObject Parameters Explained:**

```python
from btrack.btypes import PyTrackObject

obj = PyTrackObject(
    t=10,              # REQUIRED: Time frame number (integer)
                       #   Which frame was this detected in?
    
    x=100.5,           # REQUIRED: X position (float)
                       #   Horizontal position in image (pixels or µm)
    
    y=200.3,           # REQUIRED: Y position (float)
                       #   Vertical position in image
    
    z=0.0,             # REQUIRED: Z position (float)
                       #   Depth (use 0 for 2D images)
    
    label=42,          # Optional: Unique ID from segmentation
                       #   Just for bookkeeping, not used for tracking
    
    probability=0.95,  # Optional: Detection confidence (0-1)
                       #   How confident is the segmentation?
    
    dummy=False,       # Optional: Is this a dummy/placeholder?
    
    states=6,          # Optional: Number of state variables (default 6)
    
    properties={       # Optional: Additional features for tracking
        'area': 250,          # Cell size (pixels)
        'intensity': 1500,    # Average brightness
        'perimeter': 80,      # Boundary length
        'eccentricity': 0.6,  # Shape (0=circle, 1=line)
        # ... any other features you measure!
    }
)
```

**Where Do These Objects Come From?**

You create them BEFORE using bTrack, typically from segmentation output:

**Option 1: Automatic conversion from segmentation masks**
```python
from btrack.utils import segmentation_to_objects
from skimage.io import imread

# Load segmentation (labeled image where each cell has unique integer)
segmentation = imread('segmented_cells.tif')

# Automatically convert to PyTrackObjects
objects = segmentation_to_objects(
    segmentation, 
    properties=('area', 'intensity')  # Calculate these properties
)
```

**Option 2: Manual creation**
```python
from btrack.btypes import PyTrackObject

objects = []
for frame_idx, detections in enumerate(my_detections):
    for detection in detections:
        obj = PyTrackObject(
            t=frame_idx,
            x=detection['x'],
            y=detection['y'],
            z=0,  # 2D data
            properties={'area': detection['size']}
        )
        objects.append(obj)
```

**Key Concept:** 

```
PyTrackObject = One Detection (one cell at one time)
   ↓
List of PyTrackObjects = All Detections (unlinked, no identity)
   ↓
bTrack Processing
   ↓
Tracks = Linked PyTrackObjects (trajectories showing which cell is which)
```

**Summary:**
- **Before bTrack:** Individual detections (PyTrackObjects) with no identity across frames
- **After bTrack:** Detections grouped into tracks showing which cell is which over time
- **Input format:** List of PyTrackObject instances from all frames

#### Step 2: Initialize Tracklets
- For each new observation, potentially start a new tracklet
- Each tracklet gets its own Kalman filter for motion prediction

#### Step 3: Predict Future States
- For each existing tracklet, use Kalman filter to predict:
  - Where the object **will be** in next frame
  - How **uncertain** that prediction is

#### Step 4: Bayesian Linking
- For each new observation at time t:
  1. Calculate **posterior probability** of linking to each active tracklet
  2. Build a **belief matrix** of all possible linkages
  3. Choose the linkage with highest posterior probability

```
Belief Matrix Example (simplified):
                Observation 1   Observation 2   Observation 3
Tracklet A         0.85            0.10            0.05
Tracklet B         0.12            0.80            0.08
Tracklet C         0.03            0.10            0.87
```

#### Step 5: Update Tracklets
- When observation is linked to a tracklet:
  - Add observation to tracklet
  - Update Kalman filter with new measurement
  - Refine motion model

#### Step 6: Handle Unlinked Cases
- **Unlinked observations**: Start new tracklets
- **Unlinked tracklets**: Mark as "lost" (may be temporary occlusion)
- **Lost too long**: Terminate tracklet

#### Step 7: Global Optimization (Optional but Recommended)
- Generate hypotheses for each tracklet:
  - **P_FP**: Is this a false positive?
  - **P_init**: Does this start a new lineage?
  - **P_term**: Does this end at boundary/end of movie?
  - **P_link**: Should two tracklets be connected?
  - **P_branch**: Does this divide into two daughters?
  - **P_dead**: Does this cell die (apoptosis)?

- Score each hypothesis based on:
  - Spatial proximity
  - Temporal proximity
  - Prior probabilities (from biological knowledge)

- Use integer programming to find globally consistent solution

### 3.3 Mathematical Components

#### Kalman Filter Equations

**State Vector** (what we track):
```
x = [position_x, position_y, position_z, velocity_x, velocity_y, velocity_z]ᵀ
```

**Prediction Step**:
```
x̂(t|t-1) = A × x(t-1|t-1)          # Predicted state
P(t|t-1) = A × P(t-1|t-1) × Aᵀ + Q  # Predicted uncertainty
```

**Update Step** (when observation z arrives):
```
K = P(t|t-1) × Hᵀ × [H × P(t|t-1) × Hᵀ + R]⁻¹  # Kalman gain
x(t|t) = x̂(t|t-1) + K × [z - H × x̂(t|t-1)]     # Updated state
P(t|t) = [I - K × H] × P(t|t-1)                 # Updated uncertainty
```

Where:
- **A**: State transition matrix (how state evolves)
- **H**: Observation matrix (what we can measure)
- **Q**: Process noise (uncertainty in motion model)
- **R**: Measurement noise (uncertainty in detection)
- **P**: State covariance (confidence in estimate)

#### Bayesian Update for Linking

For each tracklet *i* and observation *j*:

```
P(i→j | data) ∝ P(data | i→j) × P(i→j)
                     ↑              ↑
                 Likelihood      Prior
```

**Likelihood**: Based on Mahalanobis distance
```
L = exp(-0.5 × dᵀ × P⁻¹ × d)
```
where *d* is difference between prediction and observation

**Prior**: Based on motion model and biological constraints

---

## 4. Architecture & Code Structure

### 4.1 Repository Layout

```
btrack/
├── btrack/              # Main Python package
│   ├── __init__.py      # Package entry point
│   ├── core.py          # BayesianTracker class (main API)
│   ├── config.py        # Configuration management
│   ├── btypes.py        # Data types (PyTrackObject, etc.)
│   ├── models.py        # Motion/Hypothesis/Object models
│   ├── libwrapper.py    # Python-C++ interface
│   │
│   ├── src/             # C++ implementation
│   │   ├── tracker.cc   # Main tracker logic
│   │   ├── bayes.cc     # Bayesian update calculations
│   │   ├── motion.cc    # Kalman filter implementation
│   │   ├── hypothesis.cc # Hypothesis generation
│   │   ├── tracklet.cc  # Tracklet object
│   │   └── ...
│   │
│   ├── include/         # C++ headers
│   │   ├── tracker.h
│   │   ├── bayes.h
│   │   ├── motion.h
│   │   ├── eigen/       # Linear algebra library
│   │   └── ...
│   │
│   ├── libs/            # Compiled shared library
│   │   └── libtracker.dylib (or .so, .dll)
│   │
│   ├── io/              # Input/output utilities
│   │   ├── importers.py # Load data from various formats
│   │   ├── exporters.py # Save tracks to files
│   │   └── hdf.py       # HDF5 file handling
│   │
│   ├── optimise/        # Global optimization
│   │   ├── optimiser.py # Integer programming solver
│   │   └── hypothesis.py # Hypothesis generation (Python side)
│   │
│   ├── napari/          # Napari plugin (visualization)
│   │   ├── main.py
│   │   └── widgets/
│   │
│   └── utils.py         # Utility functions
│
├── tests/               # Unit and integration tests
├── examples/            # Example notebooks
├── docs/                # Documentation (Sphinx)
└── pyproject.toml       # Project metadata & dependencies
```

### 4.2 Language Split: Python vs C++

#### Python Layer (High-level API)
- User interface
- Configuration management
- Data I/O
- Visualization integration
- Hypothesis scoring and optimization

#### C++ Layer (Performance-critical)
- Core tracking algorithm
- Bayesian update calculations
- Kalman filter operations
- Matrix operations (via Eigen library)

#### Interface
- **ctypes**: Python calls C++ functions via `libwrapper.py`
- Compiled C++ code → shared library (`.dylib`, `.so`, `.dll`)

### 4.3 Key Classes

#### Python Side

**`BayesianTracker`** (`core.py`)
- Main user-facing class
- Manages tracking pipeline
- Methods: `append()`, `track()`, `optimize()`, `export()`

**`TrackerConfig`** (`config.py`)
- Configuration container
- Validation using Pydantic
- Loads from JSON files

**`PyTrackObject`** (`btypes.py`)
- Represents a single detection (one object at one time point)
- The input to bTrack (created from segmentation)
- Properties: `t`, `x`, `y`, `z`, `label`, `features`, etc.
- See Section 3.2 Step 1 for detailed explanation

**`Tracklet`** (`btypes.py`)
- Python representation of a track
- Properties: `ID`, `parent`, `children`, `fate`, `x`, `y`, `z`, `t`

**`MotionModel`** (`models.py`)
- Defines Kalman filter matrices
- Parameters: `A`, `H`, `P`, `Q`, `R`

**`HypothesisModel`** (`models.py`)
- Parameters for global optimization
- Hypothesis types and scoring parameters

#### C++ Side

**`BayesianTracker`** (`tracker.h/.cc`)
- Core tracking engine
- Manages tracklets and Kalman filters
- Performs Bayesian updates

**`TrackletContainer`** (`tracklet.h/.cc`)
- Represents a tracklet
- Contains Kalman filter (motion model)
- Stores linked observations

**`BayesianUpdates`** (`bayes.h/.cc`)
- Computes belief matrix
- Calculates posterior probabilities

**`MotionModel`** (`motion.h/.cc`)
- Kalman filter implementation
- Prediction and update steps

---

## 5. Key Components Deep Dive

### 5.1 Configuration Files

bTrack uses JSON configuration files to define tracking parameters.

**Example: `cell_config.json`**
```json
{
  "TrackerConfig": {
    "MotionModel": {
      "name": "cell_motion",
      "dt": 1.0,
      "measurements": 3,
      "states": 6,
      "accuracy": 7.5,
      "prob_not_assign": 0.1,
      "max_lost": 5,
      "A": { "matrix": [...] },  // State transition
      "H": { "matrix": [...] },  // Observation
      "P": { "matrix": [...], "sigma": 150.0 },  // Initial covariance
      "G": { "matrix": [...], "sigma": 15.0 },   // Process noise
      "R": { "matrix": [...], "sigma": 5.0 }     // Measurement noise
    },
    "HypothesisModel": {
      "hypotheses": ["P_FP", "P_init", "P_term", "P_link", "P_branch"],
      "lambda_time": 5.0,
      "lambda_dist": 5.0,
      "theta_dist": 10.0,
      "segmentation_miss_rate": 0.1
    }
  }
}
```

**Key Parameters to Understand:**

- **`dt`**: Time between frames
- **`measurements`**: Number of measurable quantities (usually 3: x, y, z)
- **`states`**: Number of state variables (usually 6: x, y, z, vx, vy, vz)
- **`accuracy`**: Expected measurement accuracy
- **`prob_not_assign`**: Probability an object shouldn't be linked
- **`max_lost`**: Max frames an object can be missing before track ends
- **`sigma` values**: Control uncertainty levels

### 5.2 The PyTrackObject

The fundamental data unit in bTrack - represents **one detected object at one time point**.

> 💡 **See Section 3.2 Step 1** for a detailed explanation of what PyTrackObjects are, where they come from, and how to create them from segmentation data.

**Quick example:**

```python
from btrack.btypes import PyTrackObject

obj = PyTrackObject(
    t=10,           # Time frame
    x=100.5,        # X position
    y=200.3,        # Y position
    z=0.0,          # Z position (0 for 2D)
    label=42,       # Unique ID for this detection
    properties={    # Additional features
        'area': 250,
        'intensity': 1500
    }
)
```

**Key points:**
- Created BEFORE tracking (from segmentation software)
- Each object is a single detection with no identity across frames
- bTrack links them into tracks (trajectories)

### 5.3 The Tracklet Object

Output from tracking:

```python
# After tracking
tracks = tracker.tracks

track = tracks[0]
print(f"Track ID: {track.ID}")
print(f"Length: {len(track)}")
print(f"Position over time: {track.x}, {track.y}")
print(f"Time frames: {track.t}")
print(f"Parent: {track.parent}")
print(f"Children: {track.children}")
print(f"Fate: {track.fate}")  # e.g., DIVIDE, APOPTOSIS, etc.
```

### 5.4 Motion Models

Motion models encode assumptions about how objects move.

**Constant Velocity Model** (most common for cells):
```
Position(t+1) = Position(t) + Velocity(t) × dt
Velocity(t+1) = Velocity(t)  # Assume constant velocity
```

**Matrices in configuration:**
- **A (State Transition)**: How state evolves
- **H (Observation)**: What we can measure (usually just position)
- **P (Initial Covariance)**: Initial uncertainty
- **G (Process Noise)**: Random changes in motion
- **R (Measurement Noise)**: Detection uncertainty

### 5.5 Hypothesis Types

In global optimization:

| Hypothesis | Meaning | Example |
|------------|---------|---------|
| `P_FP` | False positive | Spurious detection, not a real cell |
| `P_init` | Track initialization | Cell enters field of view or appears at start |
| `P_term` | Track termination | Cell leaves field of view or movie ends |
| `P_link` | Tracklet linking | Two tracklets belong to same object |
| `P_branch` | Cell division | One tracklet splits into two |
| `P_dead` | Apoptosis | Cell dies (doesn't leave FOV) |

### 5.6 Data Flow

```
User Code
   ↓
BayesianTracker (Python)
   ↓
libwrapper.py (ctypes interface)
   ↓
libtracker.dylib (C++ shared library)
   ↓
BayesianTracker (C++)
   ↓
TrackletContainer, MotionModel, BayesianUpdates
   ↓
Eigen (matrix operations)
   ↓
Results back to Python
```

---

## 6. Learning Path

### Phase 1: Understand the Problem (1-2 hours)

**Goals**: 
- Understand what multi-object tracking is
- Learn why it's challenging
- See real examples

**Activities**:
1. ✅ Read Section 1 & 2 of this guide
2. ✅ Watch the tracking video in README.md
3. ✅ Read the papers cited in README (at least abstracts)
4. ✅ Look at example microscopy data (if available)

**Check your understanding**:
- Can you explain multi-object tracking to someone else?
- What makes cell tracking harder than tracking cars on a highway?
- Why use probabilistic methods instead of simple nearest-neighbor?

---

### Phase 2: Theory Deep Dive (3-4 hours)

**Goals**:
- Understand Bayesian inference basics
- Learn how Kalman filters work
- Grasp the two-stage tracking approach

**Activities**:
1. ✅ Read Section 2.3 and 3 of this guide carefully
2. ✅ Study Kalman filter tutorial (see Resources)
3. ✅ Work through simple Kalman filter example by hand
4. ✅ Understand belief matrix concept

**Resources**:
- Kalman Filter: http://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/
- Bayesian Inference: https://www.youtube.com/watch?v=HZGCoVF3YvM

**Check your understanding**:
- Can you write out the Kalman filter prediction step?
- What is a posterior probability?
- Why build tracklets first, then optimize globally?

---

### Phase 3: Setup & Simple Usage (2-3 hours)

**Goals**:
- Install bTrack
- Run your first tracking example
- Understand basic API

**Activities**:
1. ✅ Install bTrack: `pip install btrack`
2. ✅ Read `docs/user_guide/simple_example.rst`
3. ✅ Run the simple example from docs
4. ✅ Examine the example Jupyter notebook in `examples/`

**Exercises**:
- [ ] Load sample data
- [ ] Configure tracker with default settings
- [ ] Run tracking
- [ ] Visualize results
- [ ] Export tracks to file

**Files to read**:
- `docs/user_guide/simple_example.rst`
- `examples/example_tracking_pipeline-features.ipynb`

---

### Phase 4: Configuration & Tuning (3-4 hours)

**Goals**:
- Understand all configuration parameters
- Learn to tune for different scenarios
- Experiment with settings

**Activities**:
1. ✅ Read `docs/user_guide/configuration.rst` thoroughly
2. ✅ Examine `config.py` to see validation logic
3. ✅ Study pre-made config files in `models/` folder
4. ✅ Experiment: change parameters and see effects

**Exercises**:
- [ ] Create custom motion model for fast-moving objects
- [ ] Adjust hypothesis model for high division rate
- [ ] Tune `max_search_radius` and `max_lost`
- [ ] Compare exact vs approximate Bayesian updates

**Files to read**:
- `btrack/config.py`
- `btrack/models.py`
- `docs/user_guide/configuration.rst`

---

### Phase 5: Python Code Architecture (4-5 hours)

**Goals**:
- Understand Python codebase structure
- Learn the API design
- Know where to look for different functionality

**Activities**:
1. ✅ Read `core.py` focusing on `BayesianTracker` class
2. ✅ Study `btypes.py` for data structures
3. ✅ Examine `io/` module for import/export
4. ✅ Look at `optimise/` for global optimization

**Reading order**:
1. `btrack/__init__.py` (entry point)
2. `btrack/core.py` (main API, lines 1-200 first)
3. `btrack/btypes.py` (data types)
4. `btrack/config.py` (configuration)
5. `btrack/models.py` (model definitions)
6. `btrack/io/importers.py` and `exporters.py`
7. `btrack/optimise/optimiser.py`

**Exercises**:
- [ ] Trace code execution from `tracker.track()` call
- [ ] Find where Kalman prediction happens (in Python wrapper)
- [ ] Locate hypothesis generation code
- [ ] Understand how PyTrackObject becomes C++ object

---

### Phase 6: C++ Implementation (5-6 hours)

**Goals**:
- Understand C++ core implementation
- Learn how Python interfaces with C++
- Study performance-critical algorithms

**Activities**:
1. ✅ Read `libwrapper.py` to see Python-C++ bridge
2. ✅ Study header files in `include/` (especially `tracker.h`)
3. ✅ Read `src/tracker.cc` main tracking loop
4. ✅ Examine `src/motion.cc` for Kalman implementation
5. ✅ Study `src/bayes.cc` for belief matrix computation

**Reading order**:
1. `btrack/libwrapper.py` (interface)
2. `btrack/include/types.h` (C++ data structures)
3. `btrack/include/tracker.h` (tracker class definition)
4. `btrack/src/wrapper.cc` (Python-C++ conversion)
5. `btrack/src/tracker.cc` (main algorithm, focus on `step()` method)
6. `btrack/src/motion.cc` (Kalman filter)
7. `btrack/src/bayes.cc` (Bayesian updates)
8. `btrack/src/tracklet.cc` (tracklet implementation)

**Key concepts**:
- How ctypes calls C++ functions
- Memory management between Python/C++
- Eigen library usage for matrices
- Performance optimizations

**Exercises**:
- [ ] Find the exact calculation of posterior probability
- [ ] Trace through one Kalman update step
- [ ] Understand how belief matrix is built
- [ ] Locate where tracklets are created/destroyed

---

### Phase 7: Advanced Features (3-4 hours)

**Goals**:
- Learn about features (appearance-based tracking)
- Understand optimization algorithms
- Explore visualization with Napari

**Activities**:
1. ✅ Read `docs/user_guide/using_features.rst`
2. ✅ Study `optimise/optimiser.py` for integer programming
3. ✅ Explore Napari integration in `napari/` folder
4. ✅ Learn about HDF5 data format in `io/hdf.py`

**Exercises**:
- [ ] Run tracking with visual features (intensity, area)
- [ ] Experiment with different hypothesis sets
- [ ] Visualize tracks in Napari
- [ ] Export and analyze lineage trees

**Files to read**:
- `examples/example_tracking_pipeline-features.ipynb`
- `btrack/optimise/optimiser.py`
- `btrack/napari/main.py`
- `docs/user_guide/using_features.rst`

---

### Phase 8: Testing & Development (2-3 hours)

**Goals**:
- Understand test suite
- Learn development workflow
- Know how to contribute

**Activities**:
1. ✅ Read `docs/dev_guide/index.rst`
2. ✅ Examine test files in `tests/`
3. ✅ Run test suite: `pytest tests/`
4. ✅ Study build process in `build.sh` and `Makefile`

**Files to read**:
- `tests/test_tracker.py`
- `tests/test_config.py`
- `build.sh`
- `docs/dev_guide/index.rst`

**Exercises**:
- [ ] Run all tests locally
- [ ] Write a simple test for a new feature
- [ ] Build C++ library from source
- [ ] Make a small modification and rebuild

---

### Phase 9: Real-World Application (Ongoing)

**Goals**:
- Apply bTrack to your own data
- Develop intuition through experimentation
- Optimize for your specific use case

**Activities**:
1. ✅ Identify your tracking problem
2. ✅ Prepare your data (segmentation)
3. ✅ Start with default config, iterate
4. ✅ Tune parameters based on results
5. ✅ Validate against ground truth (if available)

**Best practices**:
- Start simple: use defaults
- Visualize intermediate results
- Tune one parameter at a time
- Keep notes on what works
- Compare with/without optimization

---

## 7. Practical Exercises

### Exercise 1: Manual Kalman Filter (Paper & Pen)

**Goal**: Deeply understand prediction/update cycle

**Scenario**: Track a cell moving right at 2 px/frame

```
Given:
- Initial position: x=10, velocity=2
- Measurement noise: σ_R = 1 px
- Process noise: σ_Q = 0.5 px/frame

Frame 0: x=10, v=2 (initial state)
Frame 1: Predict position, then observe x=12.3
Frame 2: Predict position, then observe x=14.1
```

**Tasks**:
1. Write state transition matrix A (1D version)
2. Predict state at frame 1
3. Calculate Kalman gain
4. Update state with observation
5. Repeat for frame 2

**Check**: Your predictions should get more confident (lower variance) over time.

---

### Exercise 2: Configuration Exploration

**Goal**: Understand parameter effects

**Tasks**:
1. Load example data
2. Track with default config → note results
3. Change `max_search_radius` from 100 to 20 → observe effect
4. Change `max_lost` from 5 to 2 → observe effect
5. Increase process noise `sigma` in G matrix → observe effect
6. Document: which parameters affect track fragmentation?

**Questions**:
- What happens with very small search radius?
- What happens if `max_lost` is too low?
- How does noise affect track stability?

---

### Exercise 3: Simple Synthetic Data

**Goal**: Validate understanding with controlled data

**Tasks**:
1. Create synthetic data: 3 objects moving in straight lines
```python
import numpy as np
from btrack.btypes import PyTrackObject

objects = []
for t in range(20):
    # Object 1: moves right
    objects.append(PyTrackObject(t=t, x=10+t*2, y=50, z=0, label=t*3))
    # Object 2: moves up
    objects.append(PyTrackObject(t=t, x=50, y=10+t*2, z=0, label=t*3+1))
    # Object 3: moves diagonally
    objects.append(PyTrackObject(t=t, x=10+t, y=10+t, z=0, label=t*3+2))
```

2. Track these objects with bTrack
3. Verify: you should get exactly 3 tracks
4. Add noise to positions → re-track
5. Add missing detections → re-track

**Expected outcome**: Perfect tracking, then graceful degradation with noise

---

### Exercise 4: Division Event

**Goal**: Understand global optimization with cell division

**Tasks**:
1. Create synthetic division event:
   - One cell moves, then splits into two
   - Two daughter cells move apart
   
```python
# Parent: t=0-10, moving right
# Daughters: t=10-20, moving up and down
```

2. Track without optimization → see fragmented tracks
3. Track with optimization and `P_branch` hypothesis → see lineage
4. Examine `track.parent` and `track.children` attributes
5. Visualize lineage tree

---

### Exercise 5: Feature-Based Tracking

**Goal**: Use appearance information

**Tasks**:
1. Load/create objects with `properties` (e.g., area, intensity)
2. Configure tracker to use features:
```python
config.features = ['area']
config.tracking_updates = [
    constants.BayesianUpdateFeatures.MOTION,
    constants.BayesianUpdateFeatures.VISUAL
]
```
3. Track same data with/without features
4. Compare results: does appearance help?

---

### Exercise 6: Code Reading Scavenger Hunt

**Goal**: Navigate codebase efficiently

**Find**:
1. Where is the Kalman prediction step implemented? (File & line)
2. Where are posterior probabilities calculated?
3. Where is the search radius used to filter candidates?
4. How is a tracklet marked as "lost"?
5. Where are hypothesis scores computed?
6. How does the code handle 2D vs 3D data?

**Hint**: Use `grep` or IDE search for keywords

---

### Exercise 7: Performance Comparison

**Goal**: Understand computational trade-offs

**Tasks**:
1. Create dataset with increasing numbers of objects (10, 50, 100, 500)
2. Time tracking with exact Bayesian updates
3. Time tracking with approximate Bayesian updates
4. Plot runtime vs number of objects
5. Compare track quality (if ground truth available)

**Question**: When is approximation worthwhile?

---

### Exercise 8: Build from Source

**Goal**: Understand compilation and development workflow

**Tasks**:
1. Clone repository
2. Follow dev guide to setup environment
3. Build C++ library using `build.sh`
4. Run tests: `pytest tests/`
5. Make small change to C++ code (e.g., add debug print)
6. Rebuild and verify change

**Files involved**:
- `build.sh`
- `Makefile`
- C++ sources in `src/`

---

## 8. Further Resources

### Scientific Papers

**Core bTrack papers**:
1. Ulicna et al. (2021) - Automated deep lineage tree analysis
   https://doi.org/10.3389/fcomp.2021.734559

2. Bove et al. (2017) - Local cellular neighbourhood controls proliferation
   https://doi.org/10.1091/mbc.E17-06-0368

**Foundational theory**:
3. Kalman, R. E. (1960) - Original Kalman filter paper
4. Multiple Hypothesis Tracking - Reid, D. B. (1979)

### Online Tutorials

**Kalman Filters**:
- Visual Guide: http://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/
- Interactive Tutorial: https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python

**Bayesian Inference**:
- 3Blue1Brown: https://www.youtube.com/watch?v=HZGCoVF3YvM
- Arbital Guide: https://arbital.com/p/bayes_rule/?l=1zq

**Multi-Object Tracking**:
- MOT Challenge: https://motchallenge.net/
- Survey paper: Luo et al. (2020) "Multiple Object Tracking: A Literature Review"

### Documentation

- Official docs: https://btrack.readthedocs.io
- API reference: https://btrack.readthedocs.io/en/latest/api.html
- GitHub issues: https://github.com/quantumjot/btrack/issues
- Discussions: https://github.com/quantumjot/btrack/discussions

### Related Tools

**Visualization**:
- Napari: https://napari.org (microscopy image viewer)
- Arboretum: https://github.com/quantumjot/arboretum (lineage visualization plugin)

**Cell Segmentation** (preprocessing for bTrack):
- Cellpose: https://github.com/MouseLand/cellpose
- StarDist: https://github.com/stardist/stardist
- Segment Anything (SAM): https://segment-anything.com/

**Linear Algebra** (used internally):
- Eigen library: https://eigen.tuxfamily.org
- NumPy: https://numpy.org

---

## Appendix A: Glossary

| Term | Definition |
|------|------------|
| **Bayesian Inference** | Statistical method updating probabilities based on new evidence |
| **Belief Matrix** | Matrix of posterior probabilities for all possible linkages |
| **Detection** | Single observation of an object at one time point |
| **False Negative** | Missed detection (object present but not detected) |
| **False Positive** | Spurious detection (detection without real object) |
| **Hypothesis** | Proposed relationship between tracklets |
| **Kalman Filter** | Recursive algorithm for state estimation under uncertainty |
| **Lineage** | Parent-child relationships in cell division |
| **Mahalanobis Distance** | Distance metric accounting for uncertainty |
| **Multi-Object Tracking (MOT)** | Tracking multiple moving objects over time |
| **Observation** | Same as detection |
| **Posterior Probability** | Probability after considering evidence |
| **Prior Probability** | Initial probability before evidence |
| **PyTrackObject** | bTrack's data structure representing one detected object at one time point; the fundamental input unit created from segmentation |
| **Segmentation** | Process of identifying object boundaries in images |
| **State Vector** | Vector containing position, velocity, etc. |
| **Track** | Complete trajectory of one object through time (final output after global optimization) |
| **Tracklet** | Short, reliable track segment built during local tracking; stops when uncertain; multiple tracklets are later connected in global optimization |
| **Trajectory** | Path of object through space and time |

---

## Appendix B: Quick Reference Commands

### Installation
```bash
# Standard installation
pip install btrack

# Development installation
git clone https://github.com/quantumjot/btrack.git
cd btrack
pip install -e ".[dev]"
```

### Basic Usage
```python
import btrack

# Load data
objects = btrack.utils.segmentation_to_objects(segmentation)

# Track
with btrack.BayesianTracker() as tracker:
    tracker.configure('path/to/config.json')
    tracker.append(objects)
    tracker.volume = ((0, 1200), (0, 1600))
    tracker.track()
    tracker.optimize()
    tracks = tracker.tracks

# Export
tracker.export('tracks.h5', obj_type='cell')
```

### Running Tests
```bash
# All tests
pytest tests/

# Specific test
pytest tests/test_tracker.py

# With coverage
pytest --cov=btrack tests/
```

### Building from Source
```bash
# Build C++ library
./build.sh

# Or using Make
make clean
make
```

---

## Appendix C: Learning Checklist

Track your progress through the learning path:

### Phase 1: Problem Understanding
- [ ] Read sections 1-2 of this guide
- [ ] Watch tracking video
- [ ] Read paper abstracts
- [ ] Understand MOT challenges

### Phase 2: Theory
- [ ] Understand Bayesian inference
- [ ] Learn Kalman filter basics
- [ ] Grasp two-stage approach
- [ ] Study belief matrix concept

### Phase 3: Setup & Usage
- [ ] Install bTrack
- [ ] Run simple example
- [ ] Load and track data
- [ ] Visualize results

### Phase 4: Configuration
- [ ] Read configuration docs
- [ ] Understand all parameters
- [ ] Create custom config
- [ ] Tune for specific data

### Phase 5: Python Code
- [ ] Read core.py
- [ ] Understand btypes.py
- [ ] Study io module
- [ ] Examine optimise module

### Phase 6: C++ Code
- [ ] Understand Python-C++ interface
- [ ] Read tracker.h
- [ ] Study motion.cc (Kalman)
- [ ] Examine bayes.cc

### Phase 7: Advanced Features
- [ ] Use visual features
- [ ] Understand optimization
- [ ] Try Napari integration
- [ ] Export complex data

### Phase 8: Testing & Development
- [ ] Run test suite
- [ ] Build from source
- [ ] Make small modification
- [ ] Write a test

### Phase 9: Real Application
- [ ] Apply to own data
- [ ] Iterate on parameters
- [ ] Validate results
- [ ] Share findings

---

## Appendix D: Common Pitfalls & Tips

### Common Mistakes

1. **Wrong coordinate system**: bTrack expects (x, y, z, t), not (row, col)
   ```python
   # WRONG
   obj = PyTrackObject(t=0, x=row, y=col, z=0)
   
   # CORRECT
   obj = PyTrackObject(t=0, x=col, y=row, z=0)
   ```

2. **Forgetting to set volume**: Without volume constraints, tracking may be slow
   ```python
   tracker.volume = ((0, width), (0, height))  # Always set this
   ```

3. **Inconsistent units**: All spatial parameters (search radius, sigma) must use same units
   ```python
   # If your coordinates are in pixels, search radius should be too
   config.max_search_radius = 50  # pixels
   ```

4. **2D data with z-coordinates**: Set z=0 consistently
   ```python
   obj = PyTrackObject(t=t, x=x, y=y, z=0, ...)  # z=0 for 2D
   ```

5. **Not handling missing detections**: Use `max_lost` parameter appropriately
   ```python
   config.motion_model.max_lost = 5  # Allow 5 frames of occlusion
   ```

### Pro Tips

1. **Start simple**: Use default config first, then tune
2. **Visualize**: Always visualize tracks before trusting results
3. **Validate**: If possible, compare to manual tracking ground truth
4. **Iterate**: Tracking is iterative; expect to adjust parameters
5. **Document**: Keep notes on what works for your data type
6. **Profile**: If slow, use approximate Bayesian updates
7. **Preprocess**: Good segmentation is 80% of good tracking
8. **Features help**: When motion is unpredictable, use visual features
9. **Check edges**: Objects at FOV boundaries need special attention
10. **Read logs**: bTrack provides informative logging—use it!

---

## Notes & Your Progress

*Use this space to track your learning, questions, and insights:*

### Questions to Explore:
- 
- 
- 

### Experiments Tried:
- 
- 
- 

### Insights Gained:
- 
- 
- 

### Areas for Deeper Study:
- 
- 
- 

---

*This guide created: December 2024*
*bTrack version: 0.6.x*
*For latest updates: https://github.com/quantumjot/btrack*

**Happy Tracking! 🔬🎯**

