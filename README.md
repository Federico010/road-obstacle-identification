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

Benchmark on the LostAndFound test split, averaged over three runs. The segmentation metrics are computed on the obstacle class; AUROC and average precision score the Unknown Objectness Score as an obstacle detector.

| Network | Backbone | Optimiser, lr | IoU | Dice | mAP | AUROC |
|---|---|---|---|---|---|---|
| DeepLabV3+ (atrous 3, 6, 12, stride 16) | ResNet-50 | SGD, 0.01 | 0.554 | 0.62 | 0.20 | 0.93 |
| DeepLabV3+ (atrous 3, 6, 12, stride 16) | ResNet-101 | SGD, 0.01 | 0.56 | 0.64 | 0.19 | 0.86 |
| **U-Net** | ResNet-50 | SGD, 0.001 | **0.57** | **0.65** | **0.46** | **0.96** |

- **U-Net does best on every metric**, probably because its skip connections keep the fine detail that small obstacles need. DeepLabV3+ reaches a similar IoU, but its average precision on unknown objects is less than half that of U-Net.
- **The score separates obstacles well (AUROC 0.96), but precision is the hard part (mAP 0.46).** Obstacles cover a tiny fraction of the pixels, so even a few false positives on edges and far background weigh a lot.
- **A deeper backbone did not help.** ResNet-101 lost AUROC compared with ResNet-50 at the same settings.

## Verification and fixes in this public version

The code was re-run from a clean environment, on CPU, with tests in [`tests/`](tests) (`python -m pytest tests`, 9 tests):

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

None of these changes the numbers in the table above. IoU, Dice, mAP and AUROC do not depend on λ, and the FCN was not part of the final comparison.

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

Download [Cityscapes](https://www.cityscapes-dataset.com/) and LostAndFound (Pinggera et al., IROS 2016) (registration required for Cityscapes), place them under `Datasets/`, and build the resized copies with `DatasetFactory` in [`data.py`](data.py): `python data.py` builds `LAF720x288`, used for fine-tuning and for the benchmark. Then:

```bash
# fine-tune a U-Net on LostAndFound, then run the obstacle benchmark
python train.py --model Unet --dataset LAF720x288_OH --log_dir logs/unet --epochs 30 --benchmark Obstacles --alpha 0.1
# benchmark existing weights only
python train.py --model Unet --dataset LAF720x288_OH --log_dir logs/unet --train False --weights path/to/weights.pth --benchmark Obstacles
```

Metrics, plots, segmentation examples and heatmaps are written to `--log_dir`.

## Credits

**Federico Urbini**, Andrea Pizzi and Simone Turco, Sapienza University of Rome.

Based on:
- C. Noguchi, T. Ohgushi, M. Yamanaka, *Road Obstacle Detection based on Unknown Objectness Scores*, ICRA 2024: the Unknown Objectness Score and the boundary-aware loss;
- L. Mossina, J. Dalmau, L. Andéol, *Conformal Semantic Image Segmentation: Post-hoc Quantification of Predictive Uncertainty*, CVPR Workshops 2024: conformal sets for segmentation;
- the [Cityscapes](https://www.cityscapes-dataset.com/) and LostAndFound datasets, and [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).

> This is a curated public copy of the course repository ([original](https://github.com/PulsiP/CV_PR11_road_obstacle_identification), with the [slides](https://github.com/PulsiP/CV_PR11_road_obstacle_identification/blob/main/CV%20Project%20Presentation.pdf)), rebuilt as a readable history. Figures come from the project presentation. Apache-2.0, as the original.
