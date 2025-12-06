# μSAM Paper: Full Approach and Experimental Journey

## Their Final Approach

The μSAM team arrived at a four-component system:

### 1. Iterative Training Scheme
- 8 sub-iterations per training step that simulate interactive segmentation
- Each iteration: sample prompts from GT → predict → compute loss → sample correction points
- Mask prompt sampling: Use previous prediction as mask input with 50% probability (prevents over-reliance)
- Train both interactive segmentation AND automatic instance segmentation jointly

### 2. AIS (Automatic Instance Segmentation) Decoder
A UNETR-based decoder that predicts 3 channels:
- Distance to object center (normalized per object)
- Distance to boundary
- Foreground probability

Post-processing via seeded watershed:
```
Seeds = (dist_center > threshold1) & (dist_boundary > threshold2)
markers = label(seeds)
result = watershed(-dist_center, markers, mask=foreground)
```

**Key insight:** Using both center AND boundary distances prevents:
- False merging of adjacent objects (boundary prevents)
- False splitting of non-convex objects (center prevents)

### 3. Separate Generalist Models
- **LM Generalist:** Trained on 14+ datasets (LIVECell, DeepBacs, TissueNet, NeurIPS CellSeg, PlantSeg, Cell Tracking Challenge datasets, etc.)
- **EM Generalist:** Focused on mitochondria + nuclei only (MitoLab, MitoEM, PlatyEM)
- **Critical limitation discovered:** Cannot create single unified model for all microscopy due to fundamental differences

### 4. Napari Plugin with 5 Widgets
- 2D segmentation
- 3D volumetric segmentation (slice-by-slice + merging)
- Tracking (interactive lineage tracking)
- High-throughput batch processing
- Fine-tuning widget

## Experiments They Tried Along the Way

### Phase 1: Establishing Fine-Tuning Works (Fig 2 - LIVECell)

**What they tested:**

Which parts to fine-tune (Fig 2b):
- Image encoder only
- Mask decoder only
- Prompt encoder only
- All combinations

**Finding:** Image encoder has biggest impact, but fine-tuning ALL parts yields best results

Training data requirements (Fig 2c):
- Tested 2%, 4%, 5%, 10%, 20%, 50%, 100% of LIVECell data

**Finding:** Majority of improvement achieved with just 2-5% of data

Model sizes (Extended Data Fig 1):
- ViT-T, ViT-B, ViT-L, ViT-H

**Finding:** ViT-L best trade-off between quality and speed; ViT-H no better but more expensive

### Phase 2: AIS Decoder Architecture (Methods + Supp Figs)

Approaches compared:

| Approach | Architecture | Post-Processing | mSA Score |
|----------|-------------|-----------------|-----------|
| Distance-based (their choice) | UNETR | Watershed with center+boundary distances | 0.39 |
| Affinity-based | UNETR | Mutex Watershed | 0.36 |
| Boundary-based | UNETR | Standard watershed | 0.31 |

Also tested different backbones (Supp Fig 4):
- UNETR with convolutional decoder ✓ (best)
- SAM encoder + SAM mask decoder (good for small data)
- UNet (worse for small data, catches up with more data)

### Phase 3: LM Generalist Development (Fig 3)

**Training strategy:**
- Assembled 14+ diverse LM datasets
- Trained for 250,000 iterations (longer than specialist models)

**Tested on:**
- **In-distribution:** LIVECell, DeepBacs, TissueNet, PlantSeg Root, NeurIPS CellSeg
- **Out-of-distribution:** COVID IF, PlantSeg Ovules, Lizard, Mouse Embryo

**Key findings:**
- Generalist matches/exceeds specialist on training datasets
- Clear improvement over default SAM on all OOD datasets
- AIS comparable to CellPose automatic segmentation
- **Limitation discovered:** For some data (organoids user study), generalist segments too big → default SAM better

### Phase 4: EM Generalist Development (Fig 4)

**Initial attempt:** Train general EM model for all structures

**Reality check (Extended Data Fig 8):**
- Tested on neurites (CREMI dataset) → generalist worse than default
- Tested on ER (ASEM dataset) → generalist no clear advantage
- **Root cause:** Model trained on organelles prefers segmenting organelles over compartments

**Final decision:**
- EM generalist focuses on mitochondria + nuclei only
- For other structures (ER, neurites), users must train specialist models from default SAM
- **Also found:** Works for similar morphology (cilia, microvilli) even though not trained on them

### Phase 5: Resource-Constrained Fine-Tuning (Fig 5, Extended Data Fig 10)

**Experiments:**

Inference times (Fig 5a):
- CPU vs GPU for embeddings, AIS, AMG, point/box prompts
- All model sizes (ViT-T/B/L/H)
- **Finding:** Interactive feasible on CPU (~30ms/object with precomputed embeddings)

Training with limited data (Fig 5b):
- Fine-tuned on 1, 2, 5, 10 images from COVID IF dataset
- Tested on CPU (32GB, 64GB) and GPUs
- **Finding:** Clear improvement even with 1-2 images

LoRA vs Full Fine-Tuning (Extended Data Fig 10):
- Tested parameter-efficient training
- **Finding:** LoRA slower (needs more iterations to converge) but uses less memory

Hardware configurations (Extended Data Fig 10c,d):
- CPU 32GB/64GB, GTX1080 (8GB), RTX5000 (16GB), V100 (32GB), A100 (80GB)
- **Finding:** GTX1080 can only fine-tune mask decoder + prompt encoder, not full model

### Phase 6: User Studies (Fig 6)

**Study 1: 2D Brightfield Organoids (5 annotators)**

Compared: μSAM (default, LM generalist, fine-tuned) vs CellPose (default, HIL, fine-tuned) vs Manual

**Finding:**
- Default SAM better than LM generalist for this data (generalist masks too big)
- After fine-tuning: μSAM and CellPose similar annotation time and quality
- **But:** μSAM fine-tuned model generalizes better to test set (mSA 0.51 vs 0.42 for CellPose)

**Study 2: 3D EM Nuclei (1 annotator)**

Compared: μSAM (default, fine-tuned) vs ilastik carving

**Finding:**
- Default μSAM: 84 s/object
- Fine-tuned μSAM: 24 s/object (3.5× faster, using automatic + correction)
- ilastik carving: 120 s/object

**Study 3: Tracking Fluorescence Nuclei (1 annotator)**

Compared: μSAM (default, LM generalist, fine-tuned) vs TrackMate + StarDist

**Finding:**
- LM generalist clearly better than default
- μSAM slower (23-38 s/track) than TrackMate (19 s/track)
- **But** μSAM higher quality (TRA 0.973-0.984 vs 0.950)

## Key Experimental Insights

**Training methodology is critical:** Simpler approaches (e.g., only box prompts like MedSAM) degrade interactive performance

**AIS advantages over AMG:**
- Much faster (especially on GPU)
- More consistent across LM and EM
- AMG better only for well-separated objects (EM mitochondria)

**Generalist limitations discovered through experimentation:**
- Cannot make single LM+EM model
- EM generalist only reliable for roundish organelles
- LM generalist can have dataset-specific biases

**Data efficiency validated:**
- 2-5% of data gives most improvement
- Fine-tuning on 10 images provides substantial boost

**Computational constraints forced design choices:**
- Slice-by-slice 3D instead of true 3D
- No automatic tracking (yet) - only interactive
- Separate generalists for LM/EM instead of unified model