# Generating and Detecting Synthetic Faces: GANs vs. a DenseNet Deepfake Detector

> A two-part deep learning project in **PyTorch**. Part one generates synthetic human faces with three GAN variants: **DCGAN**, **WGAN** and **WGAN-GP**. Part two detects them with a binary **real-vs-fake classifier** built on a custom **DenseNet-BC**.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-ee4c2c)
![YOLOv8](https://img.shields.io/badge/YOLOv8-face%20detection-00FFFF)
![TorchMetrics](https://img.shields.io/badge/TorchMetrics-FID-792ee5)

---

## Table of Contents

1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Pipeline](#pipeline)
4. [Part 1: Data Preparation (YOLOv8 Face Cropping)](#part-1-data-preparation-yolov8-face-cropping)
5. [Part 2: Face Generation with GANs](#part-2-face-generation-with-gans)
   - [Shared Generator](#shared-generator)
   - [DCGAN (with label smoothing and label flipping)](#21-dcgan-with-label-smoothing-and-label-flipping)
   - [WGAN (weight clipping)](#22-wgan-weight-clipping)
   - [WGAN-GP (gradient penalty)](#23-wgan-gp-gradient-penalty)
   - [Side-by-side comparison](#side-by-side-comparison)
6. [Evaluation: Fréchet Inception Distance](#evaluation-fréchet-inception-distance-fid)
7. [Results](#results)
8. [Part 3: Deepfake Detection with DenseNet](#part-3-deepfake-detection-with-densenet)
9. [Engineering Practices](#engineering-practices)
10. [Critical Review: Limitations and Lessons Learned](#critical-review-limitations-and-lessons-learned)
11. [How to Run](#how-to-run)
12. [References](#references)

---

## Overview

Generative models can now produce convincing human faces, which makes it harder to tell real images from fake ones. This project covers both sides of that problem:

| Side | Goal | Approach |
|---|---|---|
| **Generation** | Learn the distribution of real face images and sample new ones | DCGAN, WGAN, WGAN-GP trained on 64×64 face images |
| **Evaluation** | Measure the quality of the generated faces | Fréchet Inception Distance (FID) tracked across training checkpoints |
| **Detection** | Tell real faces from synthetic ones | DenseNet-BC (depth 40, growth rate 12) binary classifier |

The project also includes a preprocessing step that uses a **YOLOv8 face detector** to crop faces from raw images. This gives the models face-centred training data.

---

## Repository Structure

```
ACPR-master/
├── dcgan_with_label_flipping.ipynb   # DCGAN + label smoothing / flipping experiments
├── wgan.ipynb                        # Wasserstein GAN with weight clipping
├── wgan-gp.ipynb                     # Wasserstein GAN with gradient penalty (+ optional CelebA)
├── yolov8n-face-lindevs.pt           # Pre-trained YOLOv8-nano face detector weights
├── densenet/                         # Modular deepfake-detection package
│   ├── main.py                       # Entry point: data → model → train → test
│   ├── data/dataloader.py            # Balanced, stratified 70/15/15 split
│   ├── models/densenet.py            # DenseNet-BC implementation (from scratch)
│   ├── train/train.py                # Training loop + TensorBoard logging + best-model checkpointing
│   ├── train/validate.py             # Validation pass, aggregates logits for metrics
│   ├── evaluation/evaluate.py        # Test-set evaluation from best checkpoint
│   └── utils/metrics.py              # Accuracy, F1, Precision, Recall, ROC-AUC, Confusion Matrix
├── runs/                             # TensorBoard log directories
└── assets/                           # Figures used in this README
```

---

## Pipeline

```
 Raw images (IMDB-WIKI "wiki" subset / optional CelebA)
              │
              ▼
 ┌──────────────────────────────┐
 │ YOLOv8-face detection & crop │  → discard detections smaller than 50×50 px
 └──────────────────────────────┘
              │
              ▼
 Resize 64 → CenterCrop 64 → Normalize to [-1, 1]
              │
     ┌────────┼─────────┐
     ▼        ▼         ▼
   DCGAN     WGAN     WGAN-GP          (40 epochs, checkpoints every 5 epochs)
     └────────┼─────────┘
              ▼
    FID evaluation per checkpoint  +  loss curves  +  real-vs-fake grids
              │
              ▼
 Real / Fake image folders ─► DenseNet-BC classifier ─► Acc / F1 / ROC-AUC / CM
```

---

## Part 1: Data Preparation (YOLOv8 Face Cropping)

Raw images from the **wiki** portion of the IMDB-WIKI dataset contain a lot of background, bodies and clutter (see the training batch below). A GAN trained on that data has to model the whole scene, so it spends capacity on the background instead of the face.

To fix this, every notebook includes an optional preprocessing cell that:

1. Walks the dataset directory recursively.
2. Runs **YOLOv8n-face** (`yolov8n-face-lindevs.pt`) on each image.
3. Keeps the **first detected face** bounding box.
4. **Rejects crops smaller than 50×50 px**, which removes low-resolution faces that would add noise after upscaling.
5. Saves the crop with a `_cropped.jpg` suffix so original files are never overwritten.

<p align="center">
  <img src="assets/wgan_training_batch.png" width="420" alt="Sample training batch"/>
  <br/><em>A batch of uncropped 64×64 training images, which shows how much background the raw data contains.</em>
</p>

All images are then resized and center-cropped to **64×64**, and normalized to **[-1, 1]** to match the generator's `tanh` output.

---

## Part 2: Face Generation with GANs

All three experiments share the same hyperparameters, seed (`999`), generator and data pipeline. **Only the loss function, the discriminator/critic and the optimisation strategy change.** This makes the comparison controlled.

| Hyperparameter | Value |
|---|---|
| Image size | 64 × 64 × 3 |
| Latent vector `z` | 100-dim, 𝒩(0, 1) |
| Feature maps (`ngf`, `ndf`) | 64 |
| Batch size | 128 |
| Epochs | 40 |
| Weight init | Conv: 𝒩(0, 0.02); BatchNorm: 𝒩(1, 0.02), bias 0 |
| Checkpointing | Every 5 epochs (G, D, both optimizers, loss history) |

### Shared Generator

The generator follows the DCGAN design: a stack of transposed convolutions that progressively upsample the latent vector.

```
z (100×1×1)
 → ConvT 4×4 s1  → 512×4×4   + BN + ReLU
 → ConvT 4×4 s2  → 256×8×8   + BN + ReLU
 → ConvT 4×4 s2  → 128×16×16 + BN + ReLU
 → ConvT 4×4 s2  →  64×32×32 + BN + ReLU
 → ConvT 4×4 s2  →   3×64×64 + Tanh
```

### 2.1 DCGAN (with Label Smoothing and Label Flipping)

**Notebook:** [`dcgan_with_label_flipping.ipynb`](dcgan_with_label_flipping.ipynb)

- **Discriminator:** 4 strided convolutions (64 → 512 channels) with BatchNorm and LeakyReLU(0.2), ending in a **Sigmoid** probability.
- **Loss:** Binary Cross-Entropy (the original minimax GAN objective, with the non-saturating generator loss).
- **Optimizer:** Adam, `lr = 2e-4`, `β = (0.5, 0.999)`.

Two **regularisation tricks** that are often used to stabilise GAN training were implemented behind flags:

| Technique | Implementation | Motivation |
|---|---|---|
| **One-sided / two-sided label smoothing** | `real = 1 − α/K = 0.95`, `fake = α/K = 0.05` (α = 0.1, K = 2) | Stops the discriminator from becoming over-confident, which would make the generator's gradients vanish |
| **Label flipping** | `flip_labels()` randomly swaps 1 ↔ 0 with probability `p = 0.05` | Adds noise to the discriminator's targets, which slows it down and lowers the risk of mode collapse |

### 2.2 WGAN (Weight Clipping)

**Notebook:** [`wgan.ipynb`](wgan.ipynb)

This variant replaces the JS-divergence objective with an estimate of the **Earth-Mover (Wasserstein-1) distance**:

- **Critic** instead of discriminator. The architecture is the same, but it has **no Sigmoid** (it outputs an unbounded score) and **no BatchNorm**.
- **Losses:**
  - Critic: `L_D = −E[D(x)] + E[D(G(z))]`
  - Generator: `L_G = −E[D(G(z))]`
- **Lipschitz constraint:** the critic's weights are clipped to **[−0.01, 0.01]** after every update.
- **n_critic = 5:** the critic is updated 5 times for each generator update.
- **Optimizer:** RMSprop, `lr = 5e-5`, as recommended by Arjovsky et al. Momentum-based optimizers are known to destabilise weight-clipped WGANs.

### 2.3 WGAN-GP (Gradient Penalty)

**Notebook:** [`wgan-gp.ipynb`](wgan-gp.ipynb)

Weight clipping is a crude way to enforce the Lipschitz constraint and limits what the critic can learn. WGAN-GP replaces it with a **soft gradient-norm penalty**, which I implemented from scratch in `compute_gradient_penalty()`:

```python
ε ~ U(0, 1)
x̂ = ε·x_real + (1 − ε)·x_fake                     # random interpolates
GP = E[(‖∇_x̂ D(x̂)‖₂ − 1)²]                         # via torch.autograd.grad(create_graph=True)
L_D = −E[D(x)] + E[D(G(z))] + λ·GP,   λ = 10
```

- **No weight clipping** and **no BatchNorm in the critic**, because BatchNorm would make the per-sample gradient penalty invalid.
- **Optimizer:** Adam, `lr = 1e-4`, `β = (0.0, 0.9)`, the settings from Gulrajani et al.
- The training loop uses the **actual batch size** (`curr_batch_size`), so the last, smaller batch is handled correctly when interpolating.
- **Optional CelebA support:** setting `celeba=True` downloads the aligned CelebA dataset through `kagglehub`. This allows a comparison against a cleaner, face-aligned benchmark dataset.

### Side-by-side Comparison

| | DCGAN | WGAN | WGAN-GP |
|---|---|---|---|
| Distance minimised | Jensen–Shannon | Wasserstein-1 | Wasserstein-1 |
| D output | Probability (Sigmoid) | Unbounded score | Unbounded score |
| BatchNorm in D | ✅ | ❌ | ❌ |
| Lipschitz enforcement | — | Weight clipping ±0.01 | Gradient penalty, λ = 10 |
| D updates per G update | 1 | 5 | 5 |
| Optimizer | Adam (2e-4, β₁ = 0.5) | RMSprop (5e-5) | Adam (1e-4, β = (0, 0.9)) |
| Extra tricks | Label smoothing, label flipping | — | Interpolation-based GP |

---

## Evaluation: Fréchet Inception Distance (FID)

Generator and critic losses are hard to read in Wasserstein GANs, so they say little about image quality. I therefore built a **checkpoint-based FID evaluation**:

1. Collect all saved checkpoints with a regex and sort them by epoch.
2. For each checkpoint, load the generator in `eval()` mode.
3. Generate **10 batches × 100 images** and compare each batch with a batch of real images using `torchmetrics.FrechetInceptionDistance` (2048-dimensional Inception-v3 pool features).
4. Report the **mean FID** for each checkpoint and plot how it changes over training.

This makes it possible to choose the best checkpoint by sample quality instead of by the last epoch.

---

## Results

### WGAN (weight clipping): IMDB-WIKI, 40 epochs

| Epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | **40** |
|---|---|---|---|---|---|---|---|---|
| **Mean FID ↓** | 268.6 | 282.0 | 276.9 | 273.3 | 268.0 | 264.2 | **257.2** | 258.0 |

<p align="center">
  <img src="assets/wgan_fid_curve.png" width="48%" alt="WGAN FID over epochs"/>
  <img src="assets/wgan_losses.png" width="48%" alt="WGAN losses"/>
</p>

**Analysis**

- **FID gets worse at first and then improves steadily.** It peaks at epoch 10 (282.0) and then falls almost monotonically to **257.2 at epoch 35**, about 9% better than the peak. This early-degradation/late-recovery pattern is typical of weight-clipped critics, which take a long time to become informative.
- **The loss curves are highly unstable.** The generator loss oscillates with an amplitude that keeps growing (up to about ±1500–2000), while the critic loss stays near zero with occasional spikes. This is the known weakness of weight clipping that motivated WGAN-GP: the clipping box pushes the critic's weights to the extremes, which produces poorly conditioned gradients.
- **The absolute FID values are high.** Part of the reason is that the dataset is noisy and uncropped (multiple people, full bodies, backgrounds). The others are the evaluation protocol issues explained in the [Critical Review](#critical-review-limitations-and-lessons-learned). The values are therefore most useful for **relative comparison between epochs and models**, not as absolute quality scores.

> The DCGAN and WGAN-GP notebooks contain the same evaluation pipeline (FID per checkpoint, loss curves, real-vs-fake grids). Their outputs were cleared before committing, so only the WGAN results are shown here.

---

## Part 3: Deepfake Detection with DenseNet

**Package:** [`densenet/`](densenet/)

The second half of the project is a **binary real-vs-fake image classifier**. Unlike the GAN notebooks, it is written as a **modular Python package** that follows a standard ML project layout (data / models / train / evaluation / utils).

### Model: DenseNet-BC, Implemented from Scratch

[`densenet/models/densenet.py`](densenet/models/densenet.py) implements the DenseNet family (Huang et al., 2017) with every building block written by hand:

| Component | Description |
|---|---|
| `BasicBlock` | BN → ReLU → 3×3 Conv, concatenated with its input |
| `BottleneckBlock` | BN → ReLU → **1×1 Conv (4·k channels)** → BN → ReLU → 3×3 Conv. Cuts computation before the 3×3 conv |
| `TransitionBlock` | BN → ReLU → 1×1 Conv with **compression (θ = 0.5)** → 2×2 AvgPool |
| `DenseBlock` | Stacks *n* layers, where layer *i* receives `in_planes + i·k` channels (**dense connectivity**) |
| `DenseNet3` | 3 dense blocks, 2 transitions, global average pooling and a linear classifier. He-initialised convolutions |

The configuration used is **DenseNet-BC-40**: `depth = 40`, `growth_rate k = 12`, bottleneck and compression enabled, `dropout = 0.1`, 2 output classes.

**Why DenseNet for deepfake detection?** Concatenating feature maps lets later layers reuse **low-level texture features** directly, such as high-frequency artefacts, checkerboard patterns from transposed convolutions and colour inconsistencies. These are exactly the cues that give away GAN-generated images. DenseNet also has a very small parameter count, which lowers the risk of overfitting on a dataset of this size.

### Data Pipeline

[`densenet/data/dataloader.py`](densenet/data/dataloader.py):

- Loads an `ImageFolder` dataset with `real/` and `fake/` subfolders.
- **Balances the classes** by capping each one at **30,000 images**, so the dataset has 60,000 images at most.
- Creates a **stratified 70 / 15 / 15** train / val / test split *within each class* and then merges and shuffles the results. Both classes are therefore represented equally in every split.
- Preprocessing: Resize 224 → CenterCrop 224 → Normalize to [-1, 1].

### Training and Evaluation

- **Loss / Optimizer:** Cross-Entropy, Adam (`lr = 1e-4`, `weight_decay = 1e-5`), 20 epochs, batch size 64.
- **Multi-GPU:** the model is wrapped in `nn.DataParallel` automatically when more than one GPU is available.
- **Experiment tracking:** train/val loss and accuracy are logged to **TensorBoard**, with a timestamped run directory per experiment (`runs/deepfake_YYYYMMDD-HHMMSS`).
- **Model selection:** the weights with the best validation accuracy are saved to `best_model.pth` and reloaded for the final test.
- **Metrics** ([`utils/metrics.py`](densenet/utils/metrics.py)): Accuracy, **F1**, **Precision**, **Recall**, **ROC-AUC** (from softmax probabilities) and the **Confusion Matrix**. Reporting all of these matters for detection, because the cost of a false negative (a deepfake that passes as real) differs from the cost of a false positive.

---

## Engineering Practices

- **Reproducibility:** fixed seeds (`random`, `torch`) and `torch.use_deterministic_algorithms(True)` during GAN training.
- **Controlled experiments:** the same generator, data and hyperparameters across all GAN variants, so differences in results can be attributed to the objective function.
- **Full-state checkpointing:** generator, discriminator, both optimizer states and the loss history are saved every 5 epochs. Training can resume from any checkpoint, and every checkpoint can be evaluated afterwards.
- **Separation of concerns:** the detector is split into data / model / train / validate / evaluate / metrics modules, each with a single responsibility.
- **Experiment logging:** TensorBoard runs are timestamped automatically.
- **Hygiene:** `.gitignore` excludes raw datasets, cropped images, checkpoints and private keys.

---

## Critical Review: Limitations and Lessons Learned

Reviewing the code after the project revealed several issues. I list them here because finding them was one of the most useful parts of the project.

### GAN Evaluation

1. **Pixel-range bug in the FID input.** `compute_fid()` converts images with `(x * 255).byte()`, but the images are in **[-1, 1]**, not [0, 1]. Negative values wrap around when cast to `uint8`, so both the real and the generated images are corrupted before they reach Inception-v3. This probably inflates every reported FID substantially. **Fix:** `((x + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)`.
2. **Small-sample FID.** FID was computed on batches of 100 images and then averaged. FID is strongly biased upward at small sample sizes; the standard practice is to use at least 10k samples in a single computation. The current numbers are fine for ranking epochs within one run, but they cannot be compared with published results.
3. **Checkpoint-pattern mismatch in WGAN-GP.** The first FID cell looks for `*_small_dataset.pkl`, while training saves `wgangp_checkpoint_epoch_{n}.pkl`. The second cell uses the correct pattern.

### GAN Training

4. **Label flipping was defined but never applied.** `flip_labels()` exists, but the training loop never calls it, and both `label_smoothing` and `label_flipping` default to `False`. As committed, the DCGAN notebook runs a plain DCGAN. The next step would be an ablation that turns each flag on separately.
5. **Fixed noise batch size in WGAN.** The critic's noise uses the configured `batch_size` instead of the real batch size. This is harmless for the loss, but WGAN-GP corrects it.

### Deepfake Detector

6. **Input-resolution mismatch.** `DenseNet3` comes from the CIFAR-style DenseNet, which uses a stride-1 stem and a hard-coded `avg_pool2d(out, 8)` that assumes **32×32** inputs. With **224×224** inputs, the final feature map is 56×56, so pooling produces 7×7 maps, and `view(-1, in_planes)` then yields `49 × batch` rows. This causes a shape error in the loss, which matches the three empty TensorBoard runs in `runs/`. **Fix:** use `F.adaptive_avg_pool2d(out, 1)` and/or resize the inputs to 32–64 px, or use an ImageNet-style stem (7×7 stride-2 conv + max-pool).
7. **Slow class balancing.** `[lbl for _, lbl in dataset]` decodes every image just to read its label. `dataset.targets` gives the labels instantly.
8. **No data augmentation or LR scheduling.** Adding horizontal flips, JPEG-compression augmentation (an important robustness factor for deepfake detectors) and a cosine scheduler would be the natural next improvements.

### Future Work

- Train on the **YOLO-cropped** faces and on **CelebA**, then compare FID across all three GAN variants on the same corrected protocol.
- Close the loop: use the GAN outputs as the `fake/` class for the DenseNet detector, then measure **cross-generator generalisation** (train on DCGAN fakes, test on WGAN-GP fakes).
- Add Inception Score / KID, and precision–recall for generative models, to separate fidelity from diversity.

---

## How to Run

### Requirements

```bash
pip install torch torchvision torchmetrics[image] scikit-learn tqdm matplotlib tensorboard
pip install ultralytics opencv-python    # face cropping
pip install kagglehub                    # optional: CelebA download
```

### GANs

1. Place the images under `images/wiki/<any_subfolder>/` (the `ImageFolder` format expects at least one subfolder).
2. *(Optional)* Uncomment the YOLOv8 cell to create face crops, then point `root_dir` at the cropped folder.
3. Open the notebook you want (`dcgan_with_label_flipping.ipynb`, `wgan.ipynb` or `wgan-gp.ipynb`) and run all cells. Checkpoints are written to `checkpoints<model>/`.

### Deepfake Detector

```
images/
├── real/   # real face images
└── fake/   # GAN-generated / deepfake images
```

```bash
cd densenet
python main.py
tensorboard --logdir runs      # monitor training
```

---

## References

- Radford, Metz, Chintala. *Unsupervised Representation Learning with Deep Convolutional GANs* (DCGAN), 2015.
- Salimans et al. *Improved Techniques for Training GANs* (label smoothing), 2016.
- Arjovsky, Chintala, Bottou. *Wasserstein GAN*, 2017.
- Gulrajani et al. *Improved Training of Wasserstein GANs* (WGAN-GP), 2017.
- Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* (FID), 2017.
- Huang, Liu, van der Maaten, Weinberger. *Densely Connected Convolutional Networks*, 2017.
- Rothe, Timofte, Van Gool. *IMDB-WIKI: Deep Expectation of Apparent Age from a Single Image*, 2015.
- Liu et al. *Deep Learning Face Attributes in the Wild* (CelebA), 2015.
- YOLOv8-face weights: [lindevs/yolov8-face](https://github.com/lindevs/yolov8-face).
