# Complete Guide to Posterior Probability Parameters in bTrack

This document explains **every parameter** that affects the posterior probability calculation in the Bayesian belief matrix.

---

## Mathematical Foundation

The posterior probability for linking tracklet `i` to observation `j` is:

```
P(i→j | data) = L(j | i) × P(i→j) / Z

Where:
- L(j | i) = Likelihood (how well observation matches prediction)
- P(i→j) = Prior (baseline probability of linking)
- Z = Normalization constant
```

**Likelihood calculation:**
```
L = exp(-0.5 × d^T × P^(-1) × d)

Where:
- d = observation - prediction (innovation)
- P = covariance matrix (uncertainty in prediction)
```

**The Mahalanobis distance:**
```
M² = d^T × P^(-1) × d
L = exp(-0.5 × M²)
```

---

## Parameter Categories

1. **Kalman Filter Parameters** → Affect P (covariance)
2. **Prior Probability Parameters** → Affect P(i→j)
3. **Threshold Parameters** → Filter candidates before calculation
4. **Normalization Parameters** → Affect final posterior

---

## 1. KALMAN FILTER PARAMETERS

These determine the **prediction** and **covariance P**, which directly affect the Mahalanobis distance in the likelihood.

### 1.1 State Transition Matrix (A)

**What it is:**
- Defines how the state evolves from one frame to the next
- Maps current state → predicted next state

**Mathematical form:**
```
x(t+1) = A × x(t)

For constant velocity model:
[x_pos]     [1  0  0  dt  0  0]   [x_pos]
[y_pos]     [0  1  0  0  dt  0]   [y_pos]
[z_pos]  =  [0  0  1  0  0  dt] × [z_pos]
[x_vel]     [0  0  0  1   0  0]   [x_vel]
[y_vel]     [0  0  0  0   1  0]   [y_vel]
[z_vel]     [0  0  0  0   0  1]   [z_vel]
```

**Importance:** ⭐⭐⭐⭐⭐ (Critical)
- Defines the motion model (constant velocity, constant acceleration, etc.)
- Affects how position and velocity propagate

**How determined:**
- Based on **physics/biology** of motion
- Constant velocity is most common for cells
- Usually **not optimized** - derived from domain knowledge

**Where set:**

**File:** `btrack/models.py` (lines ~70-85)
```python
class MotionModel(BaseModel):
    A: Matrix  # State transition matrix
```

**File:** Configuration JSON
```json
"MotionModel": {
  "A": {
    "matrix": [1, 0, 0, 1, 0, 0,
               0, 1, 0, 0, 1, 0,
               0, 0, 1, 0, 0, 1,
               0, 0, 0, 1, 0, 0,
               0, 0, 0, 0, 1, 0,
               0, 0, 0, 0, 0, 1]
  }
}
```

**Used in:**
- `btrack/src/motion.cc` - Kalman prediction step
- Line: `prediction = A * state;`

---

### 1.2 Time Step (dt)

**What it is:**
- Time interval between frames
- Embedded in the A matrix for position updates

**Mathematical form:**
```
x_pos(t+1) = x_pos(t) + x_vel × dt
```

**Importance:** ⭐⭐⭐⭐
- Affects velocity scaling
- Must match your actual frame rate

**How determined:**
- **Known from experiment** (e.g., 1 frame = 5 minutes)
- Set to 1.0 if working in frame units

**Where set:**

**File:** `btrack/models.py` (line ~73)
```python
class MotionModel(BaseModel):
    dt: float = 1.0  # Time between frames
```

**File:** Configuration JSON
```json
"MotionModel": {
  "dt": 1.0
}
```

---

### 1.3 Initial Covariance (P)

**What it is:**
- Initial uncertainty when a tracklet starts
- Defines how confident we are in initial position/velocity estimates

**Mathematical form:**
```
P_initial = sigma_P² × P_matrix

P_matrix (typical):
[0.1   0     0     0     0     0  ]
[0     0.1   0     0     0     0  ]
[0     0     0.1   0     0     0  ]
[0     0     0     1     0     0  ]
[0     0     0     0     1     0  ]
[0     0     0     0     0     1  ]
```

**Importance:** ⭐⭐⭐⭐
- Affects first few frames of each tracklet
- High initial uncertainty → less confident predictions early on
- Converges after a few frames

**How determined:**
- **sigma_P**: Based on expected position uncertainty (pixels or µm)
- **P_matrix**: Diagonal values are relative uncertainties
  - Small values (0.1) → confident in position
  - Large values (1.0) → uncertain in velocity (no history yet)

**Where set:**

**File:** `btrack/models.py` (lines ~85-100)
```python
class Matrix(BaseModel):
    sigma: float = 1.0
    matrix: list[float]

class MotionModel(BaseModel):
    P: Matrix  # Initial covariance
```

**File:** Configuration JSON
```json
"MotionModel": {
  "P": {
    "sigma": 150.0,
    "matrix": [0.1, 0, 0, 0, 0, 0,
               0, 0.1, 0, 0, 0, 0,
               0, 0, 0.1, 0, 0, 0,
               0, 0, 0, 1, 0, 0,
               0, 0, 0, 0, 1, 0,
               0, 0, 0, 0, 0, 1]
  }
}
```

**Used in:**
- `btrack/src/motion.cc` - Initialization
- `btrack/src/tracklet.cc` - When creating new tracklet

---

### 1.4 Process Noise (G/Q)

**What it is:**
- Random uncertainty added at each prediction step
- Models unpredictable changes in motion

**Mathematical form:**
```
Q = sigma_G² × diag(G_matrix)

P(t+1|t) = A × P(t|t) × A^T + Q
                                ↑
                        Process noise added here
```

**Importance:** ⭐⭐⭐⭐⭐ (CRITICAL for posterior)
- **Directly affects covariance P**
- Higher Q → Higher P → Lower Mahalanobis distance penalty → Higher likelihood
- Controls how much prediction uncertainty grows each frame

**How determined:**
- **sigma_G**: Expected random change in position/velocity per frame
  - Cells: 10-20 pixels (moderate randomness)
  - Fast erratic motion: 50+ pixels
  - Very predictable: 1-5 pixels
- **G_matrix**: Relative noise for position vs. velocity
  - Position noise: 0.5 (moderate)
  - Velocity noise: 1.0 (higher - velocity changes more)

**Where set:**

**File:** `btrack/models.py` (lines ~90-95)
```python
class MotionModel(BaseModel):
    G: Matrix  # Process noise covariance
```

**File:** Configuration JSON
```json
"MotionModel": {
  "G": {
    "sigma": 15.0,
    "matrix": [0.5, 0.5, 0.5, 1, 1, 1]
  }
}
```

**Used in:**
- `btrack/src/motion.cc` (Kalman prediction)
```cpp
// Line ~150 in motion.cc
P_predicted = A * P * A.transpose() + Q;
```

**Effect on posterior:**
```
Small sigma_G (5):   → Small Q → Small P → Large M² → Small likelihood → Low posterior
Large sigma_G (50):  → Large Q → Large P → Small M² → Large likelihood → High posterior
```

---

### 1.5 Measurement Noise (R)

**What it is:**
- Uncertainty in the observations (segmentation accuracy)
- How much we trust the detected positions

**Mathematical form:**
```
R = sigma_R² × R_matrix

R_matrix (typical):
[1  0  0]
[0  1  0]
[0  0  1]

Kalman gain: K = P × H^T × (H × P × H^T + R)^(-1)
                                              ↑
                                    Measurement noise here
```

**Importance:** ⭐⭐⭐⭐
- Affects how much we trust new observations vs. predictions
- Affects Kalman gain (how much to update state)
- Indirectly affects P evolution

**How determined:**
- **sigma_R**: Segmentation/detection accuracy in pixels
  - Good segmentation: 1-5 pixels
  - Poor segmentation: 10-20 pixels
  - Manual annotation: 0.5-2 pixels

**Where set:**

**File:** `btrack/models.py` (lines ~95-100)
```python
class MotionModel(BaseModel):
    R: Matrix  # Measurement noise covariance
```

**File:** Configuration JSON
```json
"MotionModel": {
  "R": {
    "sigma": 5.0,
    "matrix": [1, 0, 0,
               0, 1, 0,
               0, 0, 1]
  }
}
```

**Used in:**
- `btrack/src/motion.cc` (Kalman update)
```cpp
// Calculate innovation covariance
S = H * P_predicted * H.transpose() + R;

// Kalman gain
K = P_predicted * H.transpose() * S.inverse();
```

**Effect on posterior:**
```
Small sigma_R (1):   → Trust observations highly → Tight P → More selective linking
Large sigma_R (20):  → Don't trust observations → Loose P → More permissive linking
```

---

### 1.6 Observation Matrix (H)

**What it is:**
- Maps state space → observation space
- Defines which state variables we can measure

**Mathematical form:**
```
z = H × x

Where:
z = [x_pos, y_pos, z_pos]^T  (what we observe)
x = [x_pos, y_pos, z_pos, x_vel, y_vel, z_vel]^T  (full state)

H = [1  0  0  0  0  0]
    [0  1  0  0  0  0]
    [0  0  1  0  0  0]
```

**Importance:** ⭐⭐
- Usually fixed (we measure position, not velocity)
- Could be modified if you directly measure velocity

**How determined:**
- **Domain knowledge**: What can you actually measure?
- Position: Always measured
- Velocity: Rarely measured directly

**Where set:**

**File:** `btrack/models.py` (lines ~88-90)
```python
class MotionModel(BaseModel):
    H: Matrix  # Observation matrix
```

**File:** Configuration JSON
```json
"MotionModel": {
  "H": {
    "matrix": [1, 0, 0, 0, 0, 0,
               0, 1, 0, 0, 0, 0,
               0, 0, 1, 0, 0, 0]
  }
}
```

---

## 2. PRIOR PROBABILITY PARAMETERS

These directly multiply the likelihood to get the posterior.

### 2.1 Probability of Not Assigning (prob_not_assign)

**What it is:**
- Prior probability that a tracklet should NOT link to any observation
- Baseline expectation that object disappeared

**Mathematical form:**
```
Prior for linking: P(link) = 1 - prob_not_assign
Prior for not linking: P(no_link) = prob_not_assign

Posterior (unnormalized):
P(i→j) = likelihood × (1 - prob_not_assign)
P(i→none) = prob_not_assign
```

**Importance:** ⭐⭐⭐⭐⭐ (CRITICAL)
- **Directly multiplies the likelihood**
- Acts as a threshold for poor matches
- Higher value → easier to stop tracklets

**How determined:**
- Based on **expected miss rate** in your data
- Frequent occlusions: 0.2-0.3 (20-30% chance of missing)
- Good data: 0.05-0.1 (5-10% chance)
- Perfect data: 0.01 (1% chance)

**Where set:**

**File:** `btrack/models.py` (line ~75)
```python
class MotionModel(BaseModel):
    prob_not_assign: float = 0.1  # Probability of not linking
```

**File:** Configuration JSON
```json
"MotionModel": {
  "prob_not_assign": 0.1
}
```

**Used in:**
- `btrack/src/bayes.cc` (Belief matrix calculation)
```cpp
// Line ~80 in bayes.cc
double prior = 1.0 - prob_not_assign;
double posterior = likelihood * prior;
```

**Effect on posterior:**
```
prob_not_assign = 0.01:  posterior = likelihood × 0.99  (strong bias to link)
prob_not_assign = 0.1:   posterior = likelihood × 0.9   (default)
prob_not_assign = 0.5:   posterior = likelihood × 0.5   (neutral)
```

---

### 2.2 Accuracy Parameter

**What it is:**
- Expected localization accuracy (not directly used in belief matrix)
- Used for other heuristics in tracking

**Importance:** ⭐⭐
- More relevant for object detection than belief matrix
- Affects some internal thresholds

**Where set:**

**File:** `btrack/models.py` (line ~74)
```python
class MotionModel(BaseModel):
    accuracy: float = 2.0  # Expected localization accuracy
```

---

## 3. FILTERING PARAMETERS

These determine which tracklet-observation pairs are even considered.

### 3.1 Maximum Search Radius (max_search_radius)

**What it is:**
- Maximum distance to search for candidate observations
- Pairs beyond this distance are NEVER considered (posterior = 0)

**Mathematical form:**
```
distance = ||observation - prediction||

if distance > max_search_radius:
    Don't calculate posterior (implicitly 0)
else:
    Calculate posterior normally
```

**Importance:** ⭐⭐⭐⭐⭐ (CRITICAL)
- **Pre-filters belief matrix** - saves computation
- Too small → Miss valid links (fragmented tracks)
- Too large → Consider spurious links (wrong associations)

**How determined:**
- **Expected maximum displacement** in one frame
- Fast cells: 100-200 pixels
- Slow cells: 20-50 pixels
- Consider 3-5× typical velocity as safety margin

**Where set:**

**File:** `btrack/config.py` (line ~83)
```python
class TrackerConfig(BaseModel):
    max_search_radius: float = constants.MAX_SEARCH_RADIUS  # Default 100
```

**File:** `btrack/constants.py`
```python
MAX_SEARCH_RADIUS = 100
```

**File:** Configuration JSON
```json
"TrackerConfig": {
  "max_search_radius": 100
}
```

**Used in:**
- `btrack/src/tracker.cc` (Candidate filtering)
```cpp
// Line ~250 in tracker.cc
if (distance > max_search_radius) {
    continue;  // Skip this observation
}
```

**Effect:**
```
max_search_radius = 20:   Only nearby observations considered
max_search_radius = 100:  Moderate range (default)
max_search_radius = 500:  Very permissive (slow, may link wrong objects)
```

---

### 3.2 Maximum Lost Frames (max_lost)

**What it is:**
- Maximum frames a tracklet can exist without an observation
- After this, tracklet is terminated (no longer in belief matrix)

**Importance:** ⭐⭐⭐⭐
- Determines tracklet lifespan
- Too low → Tracklets end prematurely
- Too high → Memory usage, computational cost

**How determined:**
- Expected **occlusion duration**
- Frequent brief occlusions: 3-5 frames
- Rare long occlusions: 10-20 frames

**Where set:**

**File:** `btrack/models.py` (line ~76)
```python
class MotionModel(BaseModel):
    max_lost: int = 5  # Max frames lost before termination
```

**File:** Configuration JSON
```json
"MotionModel": {
  "max_lost": 5
}
```

**Used in:**
- `btrack/src/tracker.cc` (Tracklet management)
```cpp
if (tracklet.lost > max_lost) {
    terminate(tracklet);
}
```

---

## 4. NORMALIZATION PARAMETERS

These affect how posteriors are normalized.

### 4.1 Update Method (BayesianUpdates)

**What it is:**
- Algorithm for computing belief matrix
- EXACT vs. APPROXIMATE

**Importance:** ⭐⭐⭐
- EXACT: Full Bayesian update (slower, accurate)
- APPROXIMATE: Fast heuristic (faster, approximate)

**Where set:**

**File:** `btrack/config.py` (line ~87)
```python
class TrackerConfig(BaseModel):
    update_method: constants.BayesianUpdates = constants.BayesianUpdates.EXACT
```

**File:** `btrack/constants.py`
```python
class BayesianUpdates(IntEnum):
    EXACT = 0
    APPROXIMATE = 1
```

**Used in:**
- `btrack/src/bayes.cc` (Belief calculation)

---

## 5. FEATURE-BASED PARAMETERS (Optional)

If using visual features (appearance), additional parameters:

### 5.1 Features List

**What it is:**
- Names of properties to use for appearance-based tracking
- E.g., ['area', 'intensity', 'shape']

**Importance:** ⭐⭐⭐ (if using features)
- Adds appearance term to likelihood

**Where set:**

**File:** `btrack/config.py` (line ~89)
```python
class TrackerConfig(BaseModel):
    features: list[str] = []  # Feature names
```

---

## SUMMARY TABLE

| Parameter | Symbol | Importance | Set In | Affects |
|-----------|--------|------------|--------|---------|
| **State Transition** | A | ⭐⭐⭐⭐⭐ | `models.py`, config JSON | Prediction |
| **Time Step** | dt | ⭐⭐⭐⭐ | `models.py`, config JSON | Velocity scaling |
| **Initial Covariance** | P | ⭐⭐⭐⭐ | `models.py`, config JSON | Early frames |
| **Process Noise** | G/Q | ⭐⭐⭐⭐⭐ | `models.py`, config JSON | **P evolution → M² → Likelihood** |
| **Measurement Noise** | R | ⭐⭐⭐⭐ | `models.py`, config JSON | Kalman gain, P |
| **Observation Matrix** | H | ⭐⭐ | `models.py`, config JSON | What we measure |
| **Prob Not Assign** | p_na | ⭐⭐⭐⭐⭐ | `models.py`, config JSON | **Prior multiplier** |
| **Max Search Radius** | r_max | ⭐⭐⭐⭐⭐ | `config.py`, config JSON | **Pre-filtering** |
| **Max Lost** | L_max | ⭐⭐⭐⭐ | `models.py`, config JSON | Tracklet lifespan |

---

## THE COMPLETE POSTERIOR CALCULATION

**Step-by-step with all parameters:**

```python
# 1. Filter by distance (uses max_search_radius)
if ||obs - pred|| > max_search_radius:
    posterior = 0
    return

# 2. Kalman prediction (uses A, dt, Q/G)
x_pred = A × x_prev
P_pred = A × P_prev × A^T + Q

# 3. Innovation (difference)
d = obs - x_pred

# 4. Mahalanobis distance (uses P from step 2)
M² = d^T × P_pred^(-1) × d

# 5. Likelihood (exponential of Mahalanobis)
L = exp(-0.5 × M²)

# 6. Prior (uses prob_not_assign)
prior = 1 - prob_not_assign

# 7. Unnormalized posterior
posterior_unnorm = L × prior

# 8. Normalization (across all observations for this tracklet)
posterior = posterior_unnorm / (sum of all posteriors + prob_not_assign)
```

---

## PARAMETER TUNING PRIORITY

If optimizing parameters, tune in this order:

1. **max_search_radius** - Get the range right first
2. **prob_not_assign** - Set baseline prior
3. **sigma_G (process noise)** - Most sensitive parameter
4. **sigma_R (measurement noise)** - Based on segmentation quality
5. **sigma_P (initial covariance)** - Less critical, converges quickly
6. **max_lost** - Based on occlusion expectations
7. **A, H, dt** - Usually fixed by domain knowledge

---

## WHERE PARAMETERS ARE ACTUALLY USED IN CODE

### Python Side:

**Configuration:**
- `btrack/config.py` - TrackerConfig class
- `btrack/models.py` - MotionModel, HypothesisModel classes

**Loading:**
- `btrack/config.py:load_config()` - Loads from JSON

### C++ Side (Actual Calculation):

**Kalman Filter:**
- `btrack/src/motion.cc:predict()` - Uses A, Q
- `btrack/src/motion.cc:update()` - Uses H, R

**Belief Matrix:**
- `btrack/src/bayes.cc:update()` - Calculates posteriors
- Uses P (from Kalman), prob_not_assign

**Tracking Loop:**
- `btrack/src/tracker.cc:step()` - Main tracking loop
- Uses max_search_radius for filtering

---

## PRACTICAL EXAMPLE

**Scenario:** Tracking fast-moving cells with good segmentation

```json
{
  "TrackerConfig": {
    "max_search_radius": 150,  // Fast cells, need large radius
    
    "MotionModel": {
      "dt": 1.0,
      "prob_not_assign": 0.05,  // Good data, low miss rate
      "max_lost": 3,            // Rarely lost
      
      "P": {
        "sigma": 100.0,          // Moderate initial uncertainty
        "matrix": [0.1, 0, 0, 0, 0, 0, ...]
      },
      
      "G": {
        "sigma": 25.0,           // Higher for fast erratic motion
        "matrix": [0.5, 0.5, 0.5, 1, 1, 1]
      },
      
      "R": {
        "sigma": 3.0,            // Good segmentation
        "matrix": [1, 0, 0, 0, 1, 0, 0, 0, 1]
      }
    }
  }
}
```

---

## CONCLUSION

The posterior probability in bTrack's Bayesian belief matrix depends on:

1. **Kalman Filter** (G, R, P, A, H) → Determines P (covariance)
2. **P (covariance)** → Determines Mahalanobis distance → Determines Likelihood
3. **prob_not_assign** → Determines Prior
4. **Likelihood × Prior** → Determines Posterior (unnormalized)
5. **Normalization** → Final posterior probability

**Most critical parameters for tuning:**
- `sigma_G` (process noise) - Directly affects P
- `prob_not_assign` - Directly multiplies likelihood
- `max_search_radius` - Filters candidates

**Everything flows through the covariance matrix P!**






