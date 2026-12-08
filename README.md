<div align="center">

# Uncertainty-Aware Road Obstacle Identification

<img src="docs/media/uos_overlay.jpg" width="720" alt="Unknown Objectness Score overlaid on a LostAndFound street scene: a small obstacle on the road is highlighted, the parked car is not"/>

<sub>Unknown Objectness Score on a LostAndFound frame. The small obstacle in the middle of the road lights up. The parked car does not, because it is an object of a <i>known</i> class.</sub>

<br><br>

**Segmentation networks only recognise the classes they were trained on.<br>This project flags the objects on the road that belong to *none* of them, and attaches a statistical guarantee to what the network is unsure about.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![segmentation_models_pytorch](https://img.shields.io/badge/segmentation__models__pytorch-U--Net%20%7C%20DeepLabV3%2B-555555)
![Cityscapes](https://img.shields.io/badge/data-Cityscapes%20%2B%20LostAndFound-2E7D32)

<sub>Computer Vision course project (Prof. Irene Amerini), Sapienza University of Rome.</sub>

</div>

---

## Why it matters

A self-driving car's segmentation network labels every pixel as road, car, person, sky and so on. A box that fell from a truck, a lost tyre or a toy on the road belongs to none of those classes, so the network **still forces it into one of them**, often *road*. That is exactly the kind of mistake that matters for safety.

This project builds a model-agnostic layer on top of any segmentation network:

- 🎯 **Unknown objects.** The network learns an extra *objectness* channel, "is this pixel part of an object?". The **Unknown Objectness Score** is high only where something is an object *and* belongs to no known class.
- 📏 **Uncertainty with a guarantee.** **Conformal prediction** turns the network's scores into a *set* of plausible classes per pixel, calibrated so that, on new images, the true class is missed for at most a chosen fraction α of the pixels. Large sets mark the regions where the network should not be trusted.
- 🔁 **Model-agnostic.** The same two layers run on an FCN, a U-Net and a DeepLabV3+, compared on the LostAndFound obstacle benchmark.

## How it works

```mermaid
flowchart LR
    IMG["RGB frame<br/>720×288, CLAHE"] --> NET["Segmentation network<br/>FCN / U-Net / DeepLabV3+"]
    NET --> SEG["Known classes<br/>(road, car, person, ...)"]
    NET --> OBJ["Objectness<br/>channel"]
    SEG --> UOS["Unknown Objectness Score"]
    OBJ --> UOS
    SEG --> CP["Conformal prediction<br/>calibrated class sets"]
    UOS --> H1["Obstacle heatmap"]
    CP --> H2["Uncertainty heatmap"]
```

| | |
|---|---|
| 🧹 **Preprocessing** | Frames are resized to 720×288 or 512×192 and enhanced with CLAHE on the lightness channel, which helps in shadows and overexposed areas. The colour-coded labels are collapsed into a small set of classes and one-hot encoded to match the network's logits. |
| 🧠 **Segmentation** | Training in three stages: pre-training on Cityscapes with coarse labels, training on Cityscapes with fine labels, then fine-tuning on LostAndFound for obstacles. The loss is a **boundary-aware binary cross-entropy** that gives extra weight to pixels on object edges, where small obstacles are easiest to lose. |
| 🎯 **Unknown Objectness Score** | For pixel *i*, with objectness *p<sub>i</sub><sup>o</sup>* and known-class probabilities *p<sub>ik</sub>*: &nbsp; ***S<sub>i</sub> = p<sub>i</sub><sup>o</sup> · ∏<sub>k</sub> (1 − p<sub>ik</sub>)***. It is high only for an object that the network does not recognise as any known class, and needs no softmax threshold. |
| 📏 **Conformal prediction** | For each pixel the set contains every class with softmax score ≥ 1 − λ (plus the top-1 class, so it is never empty). On a calibration set of *n* images, λ̂ is the smallest value with *n/(n+1) · R̂(λ) + 1/(n+1) ≤ α*, where *R̂* is the fraction of pixels whose true class falls outside the set. This is conformal risk control, and the bound then holds on new images. |

<div align="center">
<img src="docs/media/segmentation.jpg" width="760" alt="Input frame, ground truth and predicted segmentation"/><br>
<sub>Input, ground truth and prediction of the segmentation network on a street scene.</sub>
</div>

### What the two heatmaps show

<table>
<tr>
<td width="50%"><img src="docs/media/uos_raw.jpg" alt="Raw Unknown Objectness Score map: obstacles in red, a car only as a faint outline"/></td>
<td width="50%"><img src="docs/media/uos_overlay_2.jpg" alt="Unknown Objectness Score overlaid on a street with two small obstacles"/></td>
</tr>
<tr>
<td><sub><b>Raw score.</b> The obstacles saturate in red. The car is an object of a known class, so only its outline shows a little uncertainty.</sub></td>
<td><sub><b>Overlay.</b> Two small, distant obstacles on an empty road are both picked up.</sub></td>
</tr>
</table>

<div align="center">
<img src="docs/media/conformal_set_size.jpg" width="720" alt="Conformal uncertainty heatmap: number of classes in the prediction set per pixel"/><br>
<sub><b>Conformal uncertainty heatmap</b> (λ̂ = 0.997): the colour is the number of classes in each pixel's set. The road the network is sure about stays at one class (blue). Boundaries, far background and the toy car on the road need several classes to be covered (green to red).</sub>
</div>

## Results

Measured again in this public version with [`benchmark_laf.py`](benchmark_laf.py) on the LostAndFound validation split
at 192x512 (398 images), after training both networks with [`train_laf.py`](train_laf.py) (30 epochs, SGD 0.01,
ImageNet encoders, fixed epoch count: the validation split is never used to pick a checkpoint). The Unknown Objectness
Score is scored as an obstacle detector on the road + obstacle pixels and on the whole image. Segmentation threshold and
conformal λ are calibrated on one half of the images and measured on the other half.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/laf_results_dark.png">
  <img src="docs/media/laf_results_light.png" alt="LostAndFound validation scenes: camera, Unknown Objectness Score, predicted obstacle against the ground truth, conformal set size">
</picture>
<sub>U-Net on three validation scenes. Third column: green = obstacle found, red = false alarm, yellow = missed.
Last column: conformal sets at α = 0.02 hold one class almost everywhere and grow (2-3 classes) on the road surface,
where the coarse labels leave road and unlabelled ground ambiguous.</sub>

| Network | UOS AP (road) | UOS AUROC road / image | Obstacle IoU / Dice | Conformal, α = 0.02 (held-out) |
|---|---|---|---|---|
| **U-Net**, ResNet-50 | **0.43** | 0.86 / 0.93 | **0.31 / 0.47** | 1.9 % of pixels missed, 2.03 classes per set |
| **DeepLabV3+**, ResNet-50 | 0.41 | **0.92 / 0.97** | 0.23 / 0.37 | 2.0 % missed, **1.16** classes per set |
| DeepLabV3+, ResNet-101 (the team's original weights) | 0.28 | 0.91 / 0.95 | 0.02 / 0.05 | - |

- **U-Net segments obstacles best**, probably because its skip connections keep the detail of objects that cover a few
  dozen pixels at this resolution. **DeepLabV3+ separates them from the road better** (higher AUROC) and is better
  calibrated: the same 2 % coverage guarantee needs sets half the size.
- **Precision is the hard part.** Obstacles cover about 0.1 % of the pixels, so a few false alarms on edges weigh a lot
  (AP 0.43, AUROC 0.86-0.93).
- **The conformal guarantee holds on images not used for calibration.** With α = 0.02 the sets miss 1.9-2.0 % of the
  labelled pixels on the held-out half, while the top-1 class alone misses 5-7 %.
- **These are supervised obstacles.** In LostAndFound the obstacle types of the validation scenes also appear in
  training, so this measures obstacle detection on known objects, not on truly unknown ones.

## Verification and fixes in this public version

The code was re-run from a clean environment with tests in [`tests/`](tests) (`python -m pytest tests`, 10 tests):

- the Unknown Objectness Score is high only for objects of no known class, and the batched version matches the single-image one;
- the conformal sets are never empty, always contain the top-1 class and grow with λ;
- **coverage on unseen data:** on deliberately over-confident synthetic predictions, the top-1 class misses 47 % of the pixels. With λ̂ calibrated for α = 0.1 on one set of images, the miss rate on a *different* set is 8.6 %, with 3.3 of 6 classes per set on average;
- forward and backward pass of the FCN, U-Net and DeepLabV3+ at 512×192, and the boundary weighting of the loss;
- an end-to-end run of `train.py` (training, validation and the obstacle benchmark) on a small synthetic dataset.

The tests found four problems, fixed in a separate commit:

- the benchmark calibrated the conformal sets with **α = 0.99**, a bound that allows 99 % of the pixels to be missed. The calibration then returns λ̂ = 0, and the sets collapse to the top-1 class. α is now a parameter (`--alpha`, default 0.1);
- the FCN always returned a 96×256 map, whatever the input size. It now returns the input resolution;
- an off-by-one when sampling the example image (`randint` includes its upper bound);
- the data loaders asked for 24 workers regardless of the machine. They now use at most the available CPUs.

Re-running the obstacle benchmark on the real LostAndFound data found three more problems:

- **Weights were loaded with `strict=False`**. The team's LostAndFound checkpoint is a DeepLabV3+ with a ResNet-101
  encoder and a 512-channel decoder, while `train.py` builds ResNet-50 with 64 channels: the load silently kept random
  decoder layers. Loading is now strict, and `benchmark_laf.py` reads encoder and decoder width from the checkpoint.
- **The benchmark computed IoU and Dice on one channel.** With `keep_index=[8]`, the arg-max over a single channel
  marked every pixel as obstacle, so "IoU" was the share of obstacle pixels (0.001, as in the training logs). The
  networks are multi-label: the obstacle mask is now the thresholded sigmoid.
- **The conformal λ was calibrated on the last batch** and used on the same data, so the coverage guarantee was never
  checked on new images; the sets also used a softmax over a network trained with independent sigmoids, which made
  them jump to all classes at small α. `benchmark_laf.py` calibrates on one half and tests on the other, with sigmoid
  sets.

The original results table (IoU 0.55-0.57, from the project presentation) could not be reproduced: the only checkpoint
left, the ResNet-101 DeepLabV3+, gives the numbers in the last row above. The table above replaces it.

## My contribution

This was a three-person project, and all of us worked across the whole pipeline: dataset preparation and label mapping, the segmentation networks and their training, the Unknown Objectness Score and the uncertainty heatmaps, conformal calibration, the experiments and the final presentation.

For this public version I added the tests, the fixes above, the Python 3.10 support and the install script.

## Repository layout

```
train.py        CLI: dataset and network selection, training, LostAndFound benchmark
network.py      FCN (VGG-19 encoder) and the boundary-aware BCE loss
utils.py        training loop, label encoding, Unknown Objectness Score, conformal sets and calibration, heatmaps
evaluation.py   obstacle benchmark: IoU, Dice, AP, AUROC, conformal calibration, heatmaps
data.py         dataset builders for Cityscapes and LostAndFound, dataset loader with CLAHE
globals.py      label definitions and colour maps
tests/          unit and coverage tests
```

## Run it

```bash
git clone https://github.com/Federico010/road-obstacle-identification.git && cd road-obstacle-identification
./install.sh            # apt packages, .venv, PyTorch (CUDA if available), requirements, tests
source .venv/bin/activate
```

Download [Cityscapes](https://www.cityscapes-dataset.com/) and LostAndFound (Pinggera et al., IROS 2016) (registration required for Cityscapes), place them under `Datasets/`, and build the resized copies with `DatasetFactory` in [`data.py`](data.py) (`LAF192x512`, `LAF720x288`, Cityscapes variants). Then:

```bash
# train on LostAndFound and measure everything on the validation split (the numbers above)
python train_laf.py --data LAF192x512 --model Unet --out runs/Unet --epochs 30
python benchmark_laf.py --weights runs/Unet/final.pth --model Unet --data LAF192x512/val --alpha 0.02
python docs/laf_figure.py --weights runs/Unet/final.pth --data LAF192x512/val --ids 35 150 217

# the original training script (Cityscapes and LostAndFound variants), with its heatmap figures
python train.py --model Unet --dataset LAF512x192_OH --log_dir logs/unet --epochs 30 --benchmark Obstacles --alpha 0.1
```

Metrics, plots, segmentation examples and heatmaps are written to `--log_dir`.

## Credits

**Federico Urbini**, Andrea Pizzi and Simone Turco, Sapienza University of Rome.

Based on:
- C. Noguchi, T. Ohgushi, M. Yamanaka, *Road Obstacle Detection based on Unknown Objectness Scores*, ICRA 2024: the Unknown Objectness Score and the boundary-aware loss;
- L. Mossina, J. Dalmau, L. Andéol, *Conformal Semantic Image Segmentation: Post-hoc Quantification of Predictive Uncertainty*, CVPR Workshops 2024: conformal sets for segmentation;
- the [Cityscapes](https://www.cityscapes-dataset.com/) and LostAndFound datasets, and [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).

> This is a curated public copy of the course repository ([original](https://github.com/PulsiP/CV_PR11_road_obstacle_identification), with the [slides](https://github.com/PulsiP/CV_PR11_road_obstacle_identification/blob/main/CV%20Project%20Presentation.pdf)), rebuilt as a readable history. Figures come from the project presentation. Apache-2.0, as the original.
