"""
LostAndFound benchmark of a trained network, with the metrics computed on the full prediction.

  python benchmark_laf.py --weights MyNetLAF/best_weights_epoch_10.pth --data LAF192x512/val --model DeepLab

- Obstacle segmentation: the networks are trained multi-label (one sigmoid per class, BoundaryAwareBCE), so a pixel
  is an obstacle when the sigmoid of the obstacle channel (trainId 8) exceeds a threshold: 0.5, and the threshold that
  maximises IoU on a calibration half of the images, both measured on the other (test) half.
- Unknown Objectness Score (all class logits, the obstacle class last) as an obstacle detector: pixel AP and AUROC,
  inside the labelled region (road + obstacles), as in the LostAndFound protocol, and over the whole image.
- Conformal risk control (sets of classes whose sigmoid is at least 1 - lambda, plus the top-1 class; Angelopoulos et
  al.): lambda is calibrated on the calibration half with alpha = --alpha, then the share of labelled pixels whose true
  class is missing from the set is measured on the test half. The guarantee holds if that share is at most alpha.
The checkpoint is loaded strictly; the DeepLabV3+ decoder width is read from the checkpoint.
"""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import segmentation_models_pytorch as smp
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torchvision.transforms import v2

from data import CSDataset
from utils import improve_image, unknownObjectnessScoreMB

ROAD, OBSTACLE = (128, 64, 128), (0, 0, 142)


def encoder_of(state: dict) -> str:
    """resnet50 or resnet101, from the number of blocks in layer3 of the checkpoint (6 or 23)."""
    blocks = {k.split('.')[2] for k in state if k.startswith('encoder.layer3.')}
    return 'resnet101' if len(blocks) > 6 else 'resnet50'


def build(model: str, state: dict, classes: int) -> torch.nn.Module:
    if model == 'DeepLab':
        width = state['segmentation_head.0.weight'].shape[1]
        return smp.DeepLabV3Plus(encoder_name=encoder_of(state), encoder_weights=None, classes=classes, encoder_output_stride=16,
                                 decoder_atrous_rates=(3, 6, 12), activation=None, encoder_depth=5, decoder_channels=width)
    if model == 'Unet':
        return smp.Unet(encoder_name=encoder_of(state), encoder_weights=None, classes=classes, activation=None, encoder_depth=5)
    raise ValueError(model)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', required=True); p.add_argument('--data', required=True)
    p.add_argument('--model', default='DeepLab'); p.add_argument('--alpha', type=float, default=0.1)
    p.add_argument('--obstacle', type=int, default=8); p.add_argument('--road', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    state = torch.load(a.weights, map_location='cpu', weights_only=True)
    classes = state['segmentation_head.0.weight'].shape[0]
    net = build(a.model, state, classes)
    net.load_state_dict(state, strict=True)   # every tensor, no silent leftovers
    print('model', a.model, encoder_of(state), 'classes', classes)
    net = net.to(dev).eval()

    ds = CSDataset(a.data, transform_x=v2.Compose([v2.ToImage(), v2.ToDtype(dtype=torch.float32, scale=True)]))
    obst_p, obst_gt, scores, labels, scores_all, labels_all, true_p, top1, size = [], [], [], [], [], [], [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            img = cv.cvtColor(cv.imread(str(ds._x[i])), cv.COLOR_BGR2RGB)
            x = ds.transform_x(improve_image(img)).unsqueeze(0).to(dev)
            lab = cv.cvtColor(cv.imread(str(ds._y[i])), cv.COLOR_BGR2RGB)
            obst = np.all(lab == OBSTACLE, -1); road = np.all(lab == ROAD, -1)
            logits = net(x)
            prob = torch.sigmoid(logits)[0].cpu().numpy()          # multi-label: one sigmoid per class
            obst_p.append(prob[a.obstacle].astype(np.float16)); obst_gt.append(obst)
            uos = unknownObjectnessScoreMB(logits)[0, 0].cpu().numpy()
            roi = obst | road
            scores.append(uos[roi]); labels.append(obst[roi])
            sub = np.zeros_like(obst); sub[::4, ::4] = True                 # whole image, subsampled
            scores_all.append(uos[sub]); labels_all.append(obst[sub])
            gt = np.where(obst, a.obstacle, np.where(road, a.road, -1))
            m = gt >= 0
            rows, cols = np.nonzero(m)
            true_p.append(prob[gt[m], rows, cols].astype(np.float32))
            top1.append(prob.argmax(0)[m] == gt[m])
            size.append(prob[:, m].astype(np.float16))                   # for the average set size
    s, l = np.concatenate(scores), np.concatenate(labels)
    sa, la = np.concatenate(scores_all), np.concatenate(labels_all)
    print(f'images {len(ds)}; obstacle pixels {sum(g.sum() for g in obst_gt)}')
    print(f'UOS (road + obstacle region): AP {average_precision_score(l, s):.3f}  AUROC {roc_auc_score(l, s):.3f}')
    print(f'UOS (whole image):            AP {average_precision_score(la, sa):.3f}  AUROC {roc_auc_score(la, sa):.3f}')

    # half of the images calibrate (segmentation threshold, conformal lambda), the other half is the test
    rng = np.random.default_rng(a.seed); idx = rng.permutation(len(ds)); cal_ids, test_ids = idx[:len(idx) // 2], idx[len(idx) // 2:]

    def iou(ids, th):
        it = un = pp = gg = 0
        for i in ids:
            pr = obst_p[i] > th; g = obst_gt[i]
            it += np.sum(pr & g); un += np.sum(pr | g); pp += pr.sum(); gg += g.sum()
        return it / max(un, 1), 2 * it / max(pp + gg, 1), pp, gg
    ths = np.linspace(0.05, 0.95, 19)
    best = max(ths, key=lambda th: iou(cal_ids, th)[0])
    i5, d5, p5, g5 = iou(test_ids, 0.5); ib, db, pb, _ = iou(test_ids, best)
    print(f'obstacle segmentation on the test half: threshold 0.5 -> IoU {i5:.3f} Dice {d5:.3f} ({p5} of {g5} pixels predicted); '
          f'threshold {best:.2f} chosen on the calibration half -> IoU {ib:.3f} Dice {db:.3f} ({pb} predicted)')

    # conformal risk control on the labelled pixels (multi-label sets): set = {c : sigmoid_c >= 1 - lambda} plus the
    # top-1 class; loss(image, lambda) = share of pixels whose true class is not in the set
    grid = np.linspace(0, 1, 1001)
    keep = [i for i in range(len(ds)) if len(true_p[i])]
    cal_ids = [i for i in cal_ids if i in keep]; test_ids = [i for i in test_ids if i in keep]

    def losses(ids):
        return np.array([[np.mean(~((true_p[i] >= 1 - lam) | top1[i])) for lam in grid] for i in ids])
    cal, test = losses(cal_ids), losses(test_ids)
    n = len(cal); risk = (n / (n + 1)) * cal.mean(0) + 1 / (n + 1)
    k = int(np.argmax(risk <= a.alpha)) if np.any(risk <= a.alpha) else len(grid) - 1
    lam = grid[k]
    avg_size = np.mean([np.mean(np.maximum((size[i] >= 1 - lam).sum(0), 1)) for i in test_ids])
    print(f'conformal: alpha {a.alpha}, lambda {lam:.3f} on {n} calibration images; miscoverage on the {len(test_ids)} '
          f'test images {test[:, k].mean():.3f} (top-1 alone {test[:, 0].mean():.3f}); average set size {avg_size:.2f} classes')

if __name__ == '__main__':
    main()
