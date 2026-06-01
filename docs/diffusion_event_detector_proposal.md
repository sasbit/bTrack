# Proposal: Diffusion-Based Split/Merge Event Detector for bTrack

## What This Is

A small, focused machine learning model that predicts whether a tracked object is about to split, merge, or continue normally. The model is trained on synthetic data, validated on real data, and plugs directly into bTrack's existing hypothesis generation pipeline.

The "diffusion" framing is not cosmetic — the model is architecturally a denoising diffusion model applied to trajectory classification, and it exploits the physical diffusion properties of the tracked objects.

---

## What You Are Trying to Show

### The Problem

bTrack's current global optimization detects topological events (splits, merges) only **after** they happen, by examining the spatial/temporal proximity of tracklet endpoints. It has no ability to **predict** upcoming events or to use the trajectory history leading up to an event as evidence.

This means:
- Events are detected based purely on endpoint geometry, not on the physics of the trajectory
- N-way events (splitting into 3+, merging from 3+) are missed entirely because only binary combinations are generated
- No information about area/mass changes is used

### The Thesis Statement

**A learned model that observes the trajectory and area history of a tracked object can predict upcoming topological events more accurately than bTrack's purely geometric hypothesis generation, because the physics of diffusing objects produces detectable signatures before split and merge events.**

### What Signatures Exist Before a Split?

When a physical droplet is about to fragment:
1. Its **area changes** — the droplet may elongate or develop internal instabilities, causing the measured area to fluctuate
2. Its **diffusion coefficient changes** — the effective motion becomes more erratic as internal forces compete
3. Its **shape changes** — solidity and eccentricity shift as the droplet deforms before splitting
4. Its **velocity may change** — the center of mass shifts as mass redistributes internally

These are measurable from the tracklet data. A model that learns these pre-event signatures from training data can predict splits before they happen.

### What Signatures Exist Before a Merge?

When two droplets are about to coalesce:
1. Their **trajectories converge** — the inter-object distance decreases over several frames
2. Their **relative velocity** points toward each other
3. They are within a characteristic **interaction distance**

### What Is Novel

1. **No existing tracker uses trajectory history to predict topological events.** All current methods (bTrack, Ultrack, CTC challenge entries) detect events post-hoc from tracklet endpoint geometry.
2. **Framing event detection as a denoising problem** connects cell tracking to the diffusion model literature in ML, which is a rapidly growing field.
3. **Using physical diffusion signatures** (MSD anomalies, area fluctuations) as learned features grounds the ML model in physics rather than being a black box.

---

## The Complete Process

### Phase 1: Generate Synthetic Training Data

You need training data where you know the ground truth — which objects split, merged, or continued normally, and exactly when.

#### 1.1 Build a Brownian motion simulator

Write a Python script that generates trajectories of N particles undergoing 2D Brownian motion:

```python
# For each particle i at each time step t:
x[i, t+1] = x[i, t] + v[i] * dt + sqrt(2 * D * dt) * random_normal()
y[i, t+1] = y[i, t] + v[i] * dt + sqrt(2 * D * dt) * random_normal()
area[i, t] = base_area[i] + noise
```

Parameters:
- D = diffusion coefficient (estimate from your real data's MSD analysis)
- v = drift velocity (estimate from your real tracked droplets)
- base_area = the object's area in pixels
- Number of particles: 20-50 per simulation
- Number of frames: 100
- Image size: 1024 x 1024

#### 1.2 Program split events

At a scheduled time, one particle splits into N children:

```python
# At frame t_split, particle i splits into N children:
for k in range(N):
    mass_fraction[k] = random, such that sum = 1.0
    child_area[k] = parent_area * mass_fraction[k]
    child_position[k] = parent_position + random_offset (small, ~5 px)
    child_velocity[k] = random direction, magnitude ~ parent velocity
```

Before the split (frames t_split - 10 to t_split), add pre-event signatures:
- Gradually increase area fluctuation (the droplet is destabilizing)
- Increase the diffusion coefficient slightly (more erratic motion)
- Add small area growth (the droplet absorbs material before splitting)

After the split, each child diffuses independently.

#### 1.3 Program merge events

At a scheduled time, N particles merge into one:

```python
# At frame t_merge, particles i1, i2, ..., iN merge:
merged_position = weighted average of parent positions (weighted by area)
merged_area = sum of parent areas
merged_velocity = weighted average of parent velocities
```

Before the merge (frames t_merge - 10 to t_merge):
- Parent trajectories converge (add a small attractive drift toward the merge point)
- Inter-particle distance decreases

#### 1.4 Generate labels

For each particle at each frame, assign a label:
- `0` = normal (continuing to diffuse)
- `1` = pre-split (within W frames before a split event)
- `2` = pre-merge (within W frames before a merge event)

W is the prediction horizon — how many frames ahead the model should predict. Start with W = 5.

#### 1.5 Dataset size

Generate 500 simulations, each 100 frames long, with:
- 2-5 split events per simulation (mix of 2-way, 3-way, 4-way)
- 1-3 merge events per simulation (mix of 2-way, 3-way)
- The rest of the time: normal diffusion

This gives roughly:
- ~50,000 particle-frame samples labeled "normal"
- ~10,000 labeled "pre-split"
- ~5,000 labeled "pre-merge"

Split 80/10/10 into train/validation/test.

### Phase 2: Extract Features

For each particle at each frame, compute a feature vector from the last W_hist = 10 frames of trajectory history:

#### Trajectory features (from positions):
- Mean displacement per frame: $\bar{\Delta} = \frac{1}{W}\sum_{k=1}^{W} |\mathbf{x}_{t-k+1} - \mathbf{x}_{t-k}|$
- Displacement variance: how much the displacement fluctuates
- Local diffusion coefficient: $\hat{D} = \frac{1}{2d \cdot W}\sum |\Delta\mathbf{x}|^2$
- Velocity autocorrelation: are displacements correlated (directed motion) or uncorrelated (pure diffusion)?
- Trajectory curvature: is the object moving in a straight line or curving?

#### Area features (from segmentation properties):
- Current area: $A_t$
- Area change rate: $\Delta A = A_t - A_{t-W}$
- Area fluctuation: standard deviation of area over the window
- Area relative to the trajectory mean: $A_t / \bar{A}$

#### Interaction features (from nearby objects):
- Distance to nearest neighbor
- Number of neighbors within a radius R
- Relative velocity toward nearest neighbor (positive = approaching, negative = separating)

Total feature vector dimension: approximately 15-20 features per particle per frame.

### Phase 3: The Model Architecture

#### Option A: Simple MLP classifier (recommended to start)

A fully connected neural network that takes the feature vector and outputs class probabilities:

```
Input (15-20 features)
    → Linear(20, 64) → ReLU → Dropout(0.3)
    → Linear(64, 32) → ReLU → Dropout(0.3)
    → Linear(32, 3) → Softmax
Output: P(normal), P(pre-split), P(pre-merge)
```

Train with cross-entropy loss. Use class weights to handle the imbalanced dataset (many more "normal" samples than events).

This is the simplest possible model. If it works well, the result is clean and easy to explain in the thesis. If it doesn't, move to Option B.

#### Option B: LSTM sequence classifier

Instead of a hand-crafted feature vector, feed the raw trajectory (last 10 positions + areas) as a sequence:

```
Input: sequence of 10 time steps, each with (x, y, area, dx, dy, dA) = 6 values
    → LSTM(input=6, hidden=32, layers=1)
    → Linear(32, 3) → Softmax
Output: P(normal), P(pre-split), P(pre-merge)
```

The LSTM learns its own temporal features from the raw data. More powerful but harder to interpret.

#### Option C: Denoising diffusion classifier (the diffusion connection)

This is the version that makes the thesis title honest. Frame the classification as a **denoising** problem:

1. Take the trajectory window (10 frames of positions + areas)
2. Add Gaussian noise to it (the "forward diffusion" — corrupt the trajectory)
3. Train a model to **denoise** the trajectory — reconstruct the clean version
4. The reconstruction error is different for normal vs pre-split vs pre-merge trajectories, because they have different underlying dynamics
5. Use the reconstruction error profile as a classifier: high error on the "normal" reconstruction but low error on the "pre-split" reconstruction → predict split

**Implementation:**

```
Forward process: z_noisy = z_clean + sigma * noise, where sigma is a noise level

Reverse process (the model):
    Input: z_noisy (corrupted trajectory window)
    → MLP or small U-Net: predicts the noise that was added
    → z_reconstructed = z_noisy - predicted_noise

Train three separate denoisers:
    Model_normal: trained only on normal trajectories
    Model_split: trained only on pre-split trajectories  
    Model_merge: trained only on pre-merge trajectories

At inference:
    For a new trajectory window z:
        error_normal = ||z - reconstruct_normal(z + noise)||
        error_split = ||z - reconstruct_split(z + noise)||
        error_merge = ||z - reconstruct_merge(z + noise)||
    
    Predict the class with the lowest reconstruction error.
```

This is a **generative classifier** — each class has its own generative model (denoiser), and classification is done by comparing which model best explains the data. This is the principled Bayesian approach and directly connects to the DDPM literature (Ho et al., 2020, "Denoising Diffusion Probabilistic Models," NeurIPS).

### Phase 4: Training

#### 4.1 Framework

Use PyTorch. The models are small enough to train on a laptop CPU in minutes.

#### 4.2 Training procedure

For Options A and B:
- Optimizer: Adam, learning rate 1e-3
- Batch size: 256
- Epochs: 50-100 (with early stopping on validation loss)
- Class weights: inverse frequency weighting to handle imbalance
- Augmentation: add small random noise to positions (simulates measurement noise)

For Option C (denoising):
- Train each denoiser on its respective class only
- Loss: MSE between predicted noise and actual noise
- Noise schedule: fixed sigma (e.g., sigma = 0.5 * std of the trajectory features)
- Epochs: 100 per denoiser

#### 4.3 Evaluation metrics

- **Accuracy**: fraction of correctly classified frames
- **Precision per class**: of all predicted "pre-split" frames, how many were actually pre-split?
- **Recall per class**: of all actual pre-split frames, how many were detected?
- **F1 score**: harmonic mean of precision and recall
- **ROC-AUC**: area under the receiver operating characteristic curve

The key metric is **recall for the event classes** — you'd rather detect all real splits (even with some false alarms) than miss any.

### Phase 5: Integration with bTrack

The trained model plugs into bTrack's pipeline between the per-frame tracking and the global optimization:

```
Per-frame Kalman tracking → 178 tracklets
        ↓
Event detector: for each tracklet, run the model on the last W frames
        ↓
If P(pre-split) > threshold:
    Generate N-way split hypotheses for this tracklet
    Score them using the diffusion Green's function + mass conservation
        ↓
If P(pre-merge) > threshold:
    Look for nearby converging tracklets
    Generate merge hypotheses
    Score them using mass conservation
        ↓
Add these hypotheses to bTrack's standard hypothesis list
        ↓
Run the ILP optimizer on the combined set
        ↓
140+ final tracks (now with N-way events detected)
```

The model doesn't replace anything in bTrack. It **adds** new hypotheses that bTrack's current code cannot generate. The ILP optimizer still makes the final decision — if the model's hypothesis is wrong (bad score), the optimizer will select a different hypothesis instead.

### Phase 6: Validation

#### 6.1 Synthetic data experiments

Run three configurations on the synthetic test set (held out from training):

| Configuration | Event detection | Hypothesis scoring |
|---|---|---|
| **Baseline**: standard bTrack | Endpoint geometry only | bTrack's exponential scoring |
| **Ablation**: bTrack + event detector | ML model detects events | bTrack's exponential scoring |
| **Full method**: bTrack + event detector + diffusion scoring | ML model detects events | Diffusion Green's function + mass conservation |

**Metrics to compare:**
- Split detection rate (fraction of true splits found)
- Merge detection rate (fraction of true merges found)
- False event rate (fraction of detected events that aren't real)
- Mass conservation error
- Overall TRA score

**Expected results:**
- Baseline: detects some binary splits, misses all 3+ way splits and all merges
- Ablation: detects N-way events but may have higher false event rate (no physics scoring)
- Full method: detects N-way events with lower false event rate (physics scoring rejects bad candidates)

#### 6.2 Real data experiment

Run the full method on your droplet tracking data (62 frames, ~28 detections/frame). Compare:
- Number of detected events vs baseline bTrack
- Visual inspection: do the detected events look like real splits/merges?
- Mass conservation: do the detected events conserve area?

You won't have ground truth for real data, so this is qualitative validation. The synthetic experiments provide the quantitative evidence.

#### 6.3 Ablation studies

To show that each component contributes:
- Remove the area features → does split detection degrade?
- Remove the interaction features → does merge detection degrade?
- Replace diffusion Green's function scoring with bTrack's exponential → does false event rate increase?
- Change the prediction horizon W from 5 to 3, 7, 10 → what's optimal?

### Phase 7: Figures for the Thesis

1. **Training curves**: loss and accuracy vs epoch for the event detector
2. **Confusion matrix**: predicted vs true class on the synthetic test set
3. **ROC curves**: one per class, showing the precision-recall tradeoff
4. **Example trajectories**: show a pre-split trajectory with the model's prediction probability overlaid as a color gradient (green = normal, red = split imminent)
5. **Comparison table**: baseline vs ablation vs full method on all metrics
6. **Lineage trees**: ground truth vs baseline vs full method, showing correctly recovered N-way events
7. **Mass conservation plot**: parent area vs sum of children areas for detected events

---

## Why Each Step Is Novel and Relevant

| Step | Why it's novel | Why it's relevant |
|---|---|---|
| Synthetic data with BBM + programmed events | First synthetic benchmark specifically designed for N-way split/merge tracking | Provides ground truth that doesn't exist for real data |
| Pre-event trajectory features | Nobody has characterized the trajectory signatures before topological events | Grounds the ML model in physics rather than arbitrary features |
| Denoising diffusion classifier (Option C) | First application of DDPM-style classification to cell/particle tracking events | Connects tracking to the diffusion model literature |
| Diffusion Green's function scoring | First use of the physically correct transition kernel for hypothesis scoring | Replaces ad-hoc heuristics with physics |
| Mass conservation as scoring term | No existing tracker uses conservation laws for event scoring | Directly exploits the physics of the system |
| Integration with existing ILP | Non-invasive extension — adds hypotheses without changing the optimizer | Practical, can be adopted by other trackers |

---

## Tools and Libraries

- **PyTorch**: model training
- **NumPy / SciPy**: synthetic data generation, feature computation
- **scikit-learn**: evaluation metrics, ROC curves
- **matplotlib**: all figures
- **bTrack**: the tracking framework (already installed in your conda environment)
- **Jupyter notebooks**: experiments and visualization

No GPU required. The models are small (< 10,000 parameters) and the data is tabular (not images). Training takes minutes on CPU.

---

## Timeline Integration

This work fits into the existing thesis plan as follows:

- **Month 1**: Build synthetic data generator + extract features (alongside theory writing)
- **Month 2**: Train and evaluate the event detector + integrate with bTrack's hypothesis pipeline
- **Month 3**: Run validation experiments + write implementation and results chapters
- **Month 4**: Discussion, revision, submit

The event detector is an **addition** to the ILP extension work, not a replacement. Both are needed: the ILP extension handles the N-way constraint structure, and the event detector provides better candidate events to feed into it.
