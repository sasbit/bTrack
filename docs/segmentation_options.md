# Segmentation Filtering Options for bTrack

## Current Situation

Our Otsu + `remove_small_objects(min_size=50)` pipeline produces **2,859 detections** across 62 frames. Profiling these detections reveals:

| Property | Key Finding |
|---|---|
| **Area** | Median = 64 px, 75% are under 79 px. The mean (882) is inflated by a few massive blobs (max = 21,753 std). Most objects are tiny. |
| **Intensity** | Bimodal: ~25% of detections have mean intensity < 0.29 (dim, likely noise), ~50% are > 0.66 (bright, likely real). |
| **Eccentricity** | Median = 0.65. Many objects are elongated rather than round. |
| **Solidity** | Median = 0.90, but 25% are below 0.59 (highly irregular shapes). |
| **Frame consistency** | Mean persistence rate (object reappears within 20px next frame) is 74.5%, but 10 frame transitions have < 50% persistence — mainly around the artifact frames (0-1, 35-37). |
| **Detections/frame** | Mean = 46, but ranges from 8 to 683 (frame 37 spike). |

**Bottom line:** Roughly half the detections are small, dim, and irregularly shaped — classic noise. The other half are brighter, rounder, and more consistent across frames — likely real droplets.

---

## Options

### Option 1: Property-Based Thresholding (Simple & Effective)

**Idea:** After segmentation, use `regionprops` measurements to reject objects that don't look like real droplets.

**Filters to apply (independently or combined):**

| Filter | Threshold | Rationale |
|---|---|---|
| `min_area` | > 60 px | The bottom 50% are 50-64 px — right at our current cutoff. Raising it slightly removes the smallest noise. |
| `min_mean_intensity` | > 0.30 | Cuts the dim 25% of detections. Real droplets should be notably brighter than background. |
| `min_solidity` | > 0.60 | Removes the 25% most irregular shapes. Droplets are roughly convex; noise fragments are jagged. |

**Pros:** Dead simple, one line of code per filter, easy to tune.
**Cons:** Static thresholds don't adapt to intensity changes across frames.

**Implementation:**
```python
from skimage.measure import regionprops, label

def filter_by_properties(binary_mask, intensity_image,
                         min_area=60, min_intensity=0.30, min_solidity=0.60):
    labeled = label(binary_mask)
    filtered = np.zeros_like(labeled)
    for r in regionprops(labeled, intensity_image=intensity_image):
        if r.area >= min_area and r.mean_intensity >= min_intensity and r.solidity >= min_solidity:
            filtered[labeled == r.label] = r.label
    return label(filtered > 0)  # relabel contiguously
```

**Estimated impact:** Would reduce ~2,859 detections to roughly 1,500-1,800 while keeping the brightest, roundest objects.

---

### Option 2: Temporal Persistence Filter (Clever & Statistically Principled)

**Idea:** A real droplet appears in the same location across multiple consecutive frames. Noise appears randomly. Use this temporal consistency as a confidence signal.

**Method:** For each detection in frame *t*, check whether a detection exists within *r* pixels in frames *t-1* and *t+1*. If a detection has no temporal neighbors, it's likely noise.

| Parameter | Value | Rationale |
|---|---|---|
| Search radius *r* | 15-20 px | Droplets barely move between frames (max_search_radius=100 is generous; real displacement is probably < 20 px). |
| Min persistence | 2 of 3 frames | Require the object to appear in at least 2 of {t-1, t, t+1}. Single-frame flickers are almost certainly noise. |

**Implementation:**
```python
from scipy.spatial import cKDTree

def temporal_filter(segmentation_stack, radius=20, min_persistence=2):
    """Keep only detections that appear in at least min_persistence 
    of 3 consecutive frames (t-1, t, t+1) within radius pixels."""
    n_frames = len(segmentation_stack)
    centroids_per_frame = []
    
    for t in range(n_frames):
        props = regionprops(segmentation_stack[t])
        centroids_per_frame.append(
            {r.label: np.array(r.centroid) for r in props}
        )
    
    filtered = np.zeros_like(segmentation_stack)
    for t in range(n_frames):
        neighbors = []
        for dt in [-1, 1]:
            tn = t + dt
            if 0 <= tn < n_frames and len(centroids_per_frame[tn]) > 0:
                neighbor_coords = np.array(list(centroids_per_frame[tn].values()))
                neighbors.append(cKDTree(neighbor_coords))
            else:
                neighbors.append(None)
        
        for lbl, centroid in centroids_per_frame[t].items():
            count = 1  # the detection itself
            for tree in neighbors:
                if tree is not None:
                    dist, _ = tree.query(centroid)
                    if dist < radius:
                        count += 1
            if count >= min_persistence:
                filtered[t][segmentation_stack[t] == lbl] = lbl
    
    return filtered
```

**Pros:** Exploits the fundamental property of real objects (they persist over time). No tuning of intensity/shape thresholds needed. Naturally handles intensity variation across frames.
**Cons:** Drops real detections at the first and last frame (no t-1 or t+1 neighbor). Also drops detections around the artifact frames (35-37) where persistence breaks.

**Estimated impact:** Would remove most single-frame noise flickers. Based on the 74.5% mean persistence rate, roughly 25% of current detections lack temporal neighbors and would be removed.

---

### Option 3: Per-Frame Adaptive Percentile Threshold (Replaces Otsu)

**Idea:** Instead of Otsu (which swings wildly on frames with different intensity distributions), always take the top N% brightest pixels as foreground. This is immune to global brightness changes.

**Method:** For each frame, compute the Nth percentile of pixel intensities and use that as the threshold.

| Parameter | Value | Rationale |
|---|---|---|
| Percentile | 95-97 | Keeps the top 3-5% of pixels. On a 1024x1024 image, the top 3% is ~31,000 pixels — enough for ~30-60 droplet-sized objects. |

**Implementation:**
```python
def percentile_segmentation(img_stack, percentile=96, min_area=50):
    result = []
    for frame in img_stack:
        threshold = np.percentile(frame, percentile)
        binary = frame > threshold
        binary = remove_small_objects(binary, min_size=min_area)
        result.append(label(binary))
    return np.array(result)
```

**Pros:** Detection count is inherently stable across frames (always the top N% of pixels, regardless of absolute brightness). Eliminates the Otsu instability problem entirely.
**Cons:** The optimal percentile depends on how much of the image is foreground — needs tuning. Doesn't distinguish bright noise from bright droplets.

**Estimated impact:** Would give very consistent detection counts (~30-60 per frame) with no frame-to-frame variance from threshold swings.

---

### Option 4: Signal-to-Local-Background Ratio (Most Principled)

**Idea:** Instead of thresholding absolute intensity, measure each object's brightness *relative to its local background*. A real droplet is significantly brighter than its immediate surroundings. Noise has intensity similar to the local background.

**Method:** For each detected object, compute:

\[
\text{SNR} = \frac{\text{mean\_intensity}(object) - \text{mean\_intensity}(local\_background)}{\text{std}(local\_background)}
\]

An object with SNR > 3 is a "3-sigma detection" — its brightness is 3 standard deviations above the local background noise floor. This is a standard confidence threshold in signal detection theory.

**Implementation:**
```python
from skimage.morphology import dilation, disk

def snr_filter(labeled_frame, intensity_image, min_snr=3.0):
    """Keep only objects whose mean intensity is min_snr standard 
    deviations above their local background."""
    filtered = np.zeros_like(labeled_frame)
    
    for r in regionprops(labeled_frame, intensity_image=intensity_image):
        # Dilate the object mask to get a ring of local background
        obj_mask = labeled_frame == r.label
        dilated = dilation(obj_mask, disk(10))
        bg_mask = dilated & ~obj_mask & (labeled_frame == 0)
        
        if bg_mask.sum() < 10:
            continue
            
        bg_pixels = intensity_image[bg_mask]
        bg_mean = bg_pixels.mean()
        bg_std = bg_pixels.std()
        
        if bg_std > 0:
            snr = (r.mean_intensity - bg_mean) / bg_std
            if snr >= min_snr:
                filtered[obj_mask] = r.label
    
    return filtered
```

**Pros:** Statistically principled — a 3-sigma threshold gives a false positive rate of ~0.13% per pixel assuming Gaussian noise. Adapts automatically to local illumination variations. Intensity-artifact frames won't fool it because both the object and its background scale together.
**Cons:** Slightly more expensive (needs to compute background stats per object). The "3 sigma" assumption relies on background noise being approximately Gaussian.

**Estimated impact:** Would aggressively remove dim, low-contrast detections. Only objects clearly standing out from their local surroundings survive.

---

### Option 5: Combine Options 1 + 2 (Recommended Starting Point)

**Idea:** Apply property filtering first (cheap, removes the obvious junk), then temporal persistence (removes the remaining single-frame flickers). This is a two-pass approach that combines spatial and temporal evidence.

**Pipeline:**
```
Otsu → remove_small_objects(50) → property filter (area, intensity, solidity) → temporal filter
```

**Rationale:** Each filter catches a different type of false positive:
- Property filter catches: dim noise, irregular fragments, tiny specks
- Temporal filter catches: transient artifacts that happen to be bright/round but only appear in one frame

**Implementation:** Chain Option 1 then Option 2. No additional complexity.

**Estimated impact:** Would likely reduce detections from ~2,859 to ~800-1,200, with dramatically improved temporal consistency. This should give bTrack much longer, cleaner tracks.

---

## Comparison Summary

| Option | Complexity | What it catches | Adapts to intensity changes | Uses temporal info |
|---|---|---|---|---|
| 1. Property thresholds | Trivial | Dim, small, irregular objects | No | No |
| 2. Temporal persistence | Low | Single-frame flickers | Yes (implicitly) | Yes |
| 3. Percentile threshold | Trivial | Replaces Otsu entirely | Yes | No |
| 4. SNR filter | Moderate | Low-contrast objects | Yes | No |
| 5. Options 1 + 2 combined | Low | Both noise types | Partially | Yes |

## Recommendation

**Start with Option 5** (property filtering + temporal persistence). It's simple, covers both spatial and temporal noise, and requires no changes to the underlying Otsu segmentation. If the artifact frames (35-37) remain problematic, add **Option 3** (replace Otsu with percentile thresholding) to stabilize detection counts.

If you want maximum statistical rigor, **Option 4** (SNR filter) is the most principled, but only worth the added complexity if Options 1-3 don't give you clean enough tracks.
