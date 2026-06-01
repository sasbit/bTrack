# Research Landscape: Multi-Object Tracking with Topological Events

This document maps out the research area your thesis falls under, the key problems, foundational methods, and papers you should read.

---

## What Area of Research This Is

Your thesis sits at the intersection of three fields:

### 1. Multi-Object Tracking (MOT)

The general problem: given a sequence of frames with detected objects, determine which detection in frame t corresponds to which detection in frame t+1. This is called the **data association problem** and is the central challenge in MOT.

Your work is specifically within the subfield of **tracking-by-detection**, where segmentation/detection is a separate upstream step and the tracker only receives point detections. bTrack follows this paradigm.

### 2. Biological Cell Tracking

A specialized application of MOT where the objects are living cells observed through microscopy. What makes cell tracking different from tracking cars or pedestrians:

- **Cells divide** (one object becomes two or more)
- **Cells can merge** (two or more objects become one)
- **Cells can die** (apoptosis — an object disappears without leaving the field of view)
- **Cell appearance is often ambiguous** (cells look similar to each other)
- **The lineage tree matters** (who is the parent of whom is scientifically important)

Standard MOT assumes a fixed number of objects that enter/exit but never split or merge. Cell tracking requires **variable object cardinality with topological transitions**.

### 3. Combinatorial Optimization for Track Assembly

After frame-by-frame linking produces tracklets, the global optimization step assembles them into complete trajectories. This is formulated as an **integer linear program (ILP)** or a **minimum-cost network flow** problem. Your thesis extends this formulation to handle N-way topological events.

---

## The Core Problem You Are Solving

bTrack currently supports:
- **Binary division**: 1 parent splits into exactly 2 children
- **No merging**: declared in the code but not implemented

Your thesis extends this to:
- **N-way division**: 1 parent splits into N >= 2 children of potentially unequal size
- **N-way merging**: N >= 2 parents merge into 1 child
- **Mass conservation**: the total area/mass should be approximately conserved through split and merge events

This is a **graph topology problem**: the lineage structure changes from a binary tree to a general directed acyclic graph (DAG) where nodes can have arbitrary in-degree (merges) and out-degree (splits).

---

## Foundational Methods You Should Understand

### The Kalman Filter

The recursive state estimator used by bTrack for frame-by-frame prediction and correction. bTrack uses a linear Kalman filter with a constant-velocity motion model.

**Key reference:**
- Kalman, R.E. (1960). "A New Approach to Linear Filtering and Prediction Problems." *Journal of Basic Engineering*, 82(1), 35-45.

You already understand this from our walkthrough. It is the mathematical foundation of bTrack's per-frame tracking.

### Probabilistic Data Association

The belief matrix in bTrack is a form of **probabilistic data association** — computing the posterior probability of each possible (track, detection) assignment. This comes from a family of methods:

- **Nearest Neighbor (NN)**: assign each track to the closest detection. Simplest, but fails in crowded scenes.
- **Global Nearest Neighbor (GNN)**: find the assignment that minimizes total distance across all tracks simultaneously. Better, but makes hard decisions.
- **Joint Probabilistic Data Association Filter (JPDAF)**: maintain soft probabilities for all possible assignments. bTrack's belief matrix is essentially this.
- **Multiple Hypothesis Tracking (MHT)**: maintain multiple complete assignment hypotheses across time and defer decisions until more evidence arrives.

**Key references:**
- Bar-Shalom, Y. and Fortmann, T.E. (1988). *Tracking and Data Association*. Academic Press. (The foundational textbook)
- Reid, D.B. (1979). "An Algorithm for Tracking Multiple Targets." *IEEE Transactions on Automatic Control*, 24(6), 843-854. (The original MHT paper)

### Integer Linear Programming for Track Assembly

bTrack's global optimization step formulates track assembly as an ILP. This approach was pioneered for cell tracking by the EPFL group:

**Key references:**
- Bise, R., Yin, Z., and Kanade, T. (2011). "Reliable Cell Tracking by Global Data Association." *IEEE International Symposium on Biomedical Imaging*, pp. 1004-1010. (Cited in bTrack's source code — the direct inspiration for bTrack's optimizer)
- Al-Kofahi, O. et al. (2006). "Automated Cell Lineage Construction." *Cell Cycle*, 5(3), 327-335. (Also cited in bTrack's source code)
- Jug, F. et al. (2014). "Optimal Joint Segmentation and Tracking of Escherichia Coli in the Mother Machine." *Bayesian and Graphical Models for Biomedical Imaging*, LNCS 8677. (Joint segmentation and tracking via ILP)

### Network Flow Formulations

An alternative to ILP for global tracking. The tracking problem is cast as finding minimum-cost flows through a directed graph where nodes are detections and edges are possible links. Splitting and merging are modeled as flow divergence and convergence.

**Key references:**
- Zhang, L., Li, Y., and Nevatia, R. (2008). "Global Data Association for Multi-Object Tracking Using Network Flows." *CVPR*. (Foundational network flow tracking paper)
- Ben Shitrit, H. et al. (2014). "Multi-Commodity Network Flow for Tracking Multiple People." *IEEE TPAMI*, 36(8), 1614-1627. (Multi-commodity flows for handling identity)
- Haubold, C. et al. (2016). "A Generalized Successive Shortest Paths Solver for Tracking Dividing Targets." *ECCV*. (Extends network flow to handle cell division — directly relevant to your thesis)

---

## Methods Specifically for Division and Merging

### Binary Division in Tracking

Most existing methods handle only binary division (1 -> 2). The standard approach in ILP-based trackers:

- Generate a "division hypothesis" for each tracklet that could be a parent
- Find candidate children: two tracklets starting near where the parent ended
- Score based on spatial proximity, temporal proximity, and sometimes cell cycle state
- Include in the ILP as a constraint connecting one parent to two children

This is exactly what bTrack does. Your thesis extends this to N children.

**Key references:**
- Ulicna, K., Vallardi, G., Charras, G., and Lowe, A.R. (2021). "Automated Deep Lineage Tree Analysis Using a Bayesian Single Cell Tracking Approach." *Frontiers in Computer Science*, 3:734559. (The bTrack paper — read this first)
- Bove, A. et al. (2017). "Local Cellular Neighbourhood Controls Proliferation in Cell Competition." *Molecular Biology of the Cell*, 28, 3215-3228. (The original bTrack application paper)
- Magnusson, K.E.G. et al. (2015). "Global Linking of Cell Tracks Using the Viterbi Algorithm." *IEEE TMI*, 34(4), 911-929. (Alternative approach using Viterbi decoding for lineage construction)

### Merging in Tracking

Cell merging (fusion) is far less studied than division. Most trackers either:
- Ignore it entirely (bTrack's current state)
- Model it as the reverse of division (two parents, one child)
- Handle it through post-processing heuristics

**Key references:**
- Arbelle, A. and Bhagavatula, R. (2019). "Microscopy Cell Segmentation via Convolutional LSTM Networks." *IEEE ISBI*. (Addresses temporal consistency but not explicit merge modeling)
- Ultrack: Bragantini, J. et al. (2024). "Ultrack: Pushing the Limits of Cell Tracking across Biological Scales." *bioRxiv*. (Recent tracker that handles segmentation uncertainty — relevant for how merge/split candidates are generated from overlapping segmentation hypotheses)

### N-way Events (Your Thesis Problem)

N-way splitting and merging (where N > 2) is largely **unexplored** in the cell tracking literature. This is because biological cells almost always divide into exactly 2. Your application — synthetic cells / protocells / droplets — is different because:

- Droplets can fragment into multiple pieces simultaneously
- Droplets can coalesce from multiple sources
- Mass is approximately conserved but unevenly distributed

The closest existing work comes from:

**Particle tracking in physics:**
- Particle physics event reconstruction handles N-way vertex topologies (one particle decays into N products). The methods are different (energy-momentum conservation, detector geometry) but the combinatorial structure is analogous.

**Droplet coalescence tracking:**
- The fluid dynamics community tracks droplet coalescence and breakup, but typically uses Eulerian (field-based) methods rather than Lagrangian (object-based) tracking.

**This is a genuine gap in the literature** — extending Bayesian tracking frameworks to handle arbitrary-order topological events with mass conservation. Your thesis would be one of the first to address this systematically.

---

## Modern / ML-Based Approaches

For context on where the field is heading (useful for your thesis discussion section):

### Graph Neural Networks for Tracking

Replace hand-crafted ILP with learned models that predict associations directly on a graph of detections.

- Brasó, G. and Leal-Taixé, L. (2020). "Learning a Neural Solver for Multiple Object Tracking." *CVPR*. (Pioneering GNN tracker)

### Transformer-Based Tracking

- Payer, C. et al. (2024). "Trackastra: Transformer-Based Cell Tracking for Live-Cell Microscopy." *arXiv:2405.15700*. (Recent transformer tracker for cells)

### Diffusion Models for Trajectory Prediction

The mathematical connection between physical Brownian diffusion (what your droplets do) and score-based generative models (modern ML).

- Gu, T. et al. (2024). "Diffusion-Based Environment-Aware Trajectory Prediction." *arXiv*. (Applying diffusion models to trajectory prediction)

---

## Benchmarks and Evaluation

### Cell Tracking Challenge (CTC)

The standard benchmark for cell tracking methods. Runs since 2012, sponsored by ISBI. Provides annotated datasets and standardized metrics.

- Website: https://celltrackingchallenge.net
- Matula, P. et al. (2015). "Cell Tracking Accuracy Measurement Based on Comparison of Acyclic Oriented Graphs." *PLoS ONE*, 10(12). (The AOGM metric paper — defines how tracking accuracy is measured)
- Ulman, V. et al. (2017). "An Objective Comparison of Cell-Tracking Algorithms." *Nature Methods*, 14, 1141-1152. (The comprehensive CTC comparison paper — essential reading)

Key metrics:
- **TRA** (Tracking Accuracy): evaluates temporal linking using Acyclic Oriented Graph Matching
- **DET** (Detection Accuracy): evaluates segmentation quality
- **CT/TF/BC(i)** (Complete Tracks, Track Fraction, Branching Correctness): biologically motivated metrics that specifically evaluate lineage tree accuracy

---

## Suggested Reading Order

### Start here (essential):

1. **Ulicna et al. (2021)** — the bTrack paper. Understand the system you're modifying.
2. **Bise et al. (2011)** — the ILP formulation that bTrack's optimizer is based on.
3. **Ulman et al. (2017)** — the CTC comparison paper. Understand how tracking methods are evaluated.

### Then read (mathematical foundations):

4. **Kalman (1960)** — the Kalman filter. You already understand this but should cite the original.
5. **Reid (1979)** — MHT. Understand the broader family of hypothesis-based tracking methods that bTrack belongs to.
6. **Bar-Shalom and Fortmann (1988)** — the data association textbook. Chapter on JPDAF is directly relevant to bTrack's belief matrix.

### Then read (extensions relevant to your thesis):

7. **Haubold et al. (2016)** — network flow tracking with division. The closest existing work to what you're doing, but limited to binary division.
8. **Bragantini et al. (2024)** — Ultrack. Modern approach handling segmentation uncertainty, relevant for how split/merge candidates are generated.
9. **Magnusson et al. (2015)** — alternative lineage construction method. Useful for comparison.

### For the discussion section:

10. **Brasó and Leal-Taixé (2020)** — GNN tracking. Discuss how learned methods could replace the ILP.
11. **Payer et al. (2024)** — Trackastra. State-of-the-art transformer tracker.

---

## How Your Thesis Fits In

```
Multi-Object Tracking (broad field)
  └── Tracking-by-Detection (paradigm)
        └── Cell / Particle Tracking (application domain)
              └── Tracking with Topological Events (subproblem)
                    ├── Binary division (well-studied, bTrack does this)
                    ├── Binary merge (partially studied, bTrack stubs this)
                    └── N-way split/merge with mass conservation (YOUR THESIS)
```

Your contribution is at the bottom of this hierarchy. You are extending a well-established framework (Bayesian tracking with ILP optimization) to handle a class of events (N-way topological transitions with conservation constraints) that existing methods cannot represent. The application to synthetic cells / protocells provides the scientific motivation, and the mathematical framework (extending the ILP formulation and hypothesis generation) provides the methodological contribution.
