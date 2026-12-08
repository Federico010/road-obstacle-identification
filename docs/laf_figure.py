"""
Figure for the README: LostAndFound validation images with the Unknown Objectness Score, the predicted obstacle
mask against the ground truth, and the size of the conformal sets.
  python docs/laf_figure.py --weights runs/Unet/final.pth --data LAF192x512/val --threshold 0.35 --lam 0.994
"""
import argparse
import sys
from pathlib import Path

import cv2 as cv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_laf import OBSTACLE, build                       # noqa: E402  (OBSTACLE: label colour)
OBSTACLE_ID = 8                                                  # obstacle channel (trainId)
from data import CSDataset                                       # noqa: E402
from utils import improve_image, unknownObjectnessScoreMB        # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--weights', required=True); p.add_argument('--data', required=True); p.add_argument('--model', default='Unet')
p.add_argument('--threshold', type=float, default=0.35); p.add_argument('--lam', type=float, default=0.994)
p.add_argument('--n', type=int, default=3); p.add_argument('--out', default='docs/media/laf_results')
p.add_argument('--ids', type=int, nargs='*', help='validation images to show (default: spread over the split)')
a = p.parse_args()
state = torch.load(a.weights, map_location='cpu', weights_only=True)
net = build(a.model, state, state['segmentation_head.0.weight'].shape[0]); net.load_state_dict(state, strict=True); net.eval()
ds = CSDataset(a.data, transform_x=v2.Compose([v2.ToImage(), v2.ToDtype(dtype=torch.float32, scale=True)]))
# images with a clearly visible obstacle, spread over the split
cands = []
for i in range(0, len(ds), 7):
    lab = cv.cvtColor(cv.imread(str(ds._y[i])), cv.COLOR_BGR2RGB)
    k = np.all(lab == OBSTACLE, -1).sum()
    if 150 < k < 2500:
        cands.append(i)
picks = a.ids or [cands[j] for j in np.linspace(0, len(cands) - 1, a.n).astype(int)]
for mode, surf, ink in [('light', '#ffffff', '#191919'), ('dark', '#191919', '#efefef')]:
    fig, axes = plt.subplots(len(picks), 4, figsize=(15, 2.25 * len(picks)), dpi=130); fig.patch.set_facecolor(surf)
    for r, i in enumerate(picks):
        img = cv.cvtColor(cv.imread(str(ds._x[i])), cv.COLOR_BGR2RGB)
        lab = cv.cvtColor(cv.imread(str(ds._y[i])), cv.COLOR_BGR2RGB); gt = np.all(lab == OBSTACLE, -1)
        with torch.no_grad():
            z = net(ds.transform_x(improve_image(img)).unsqueeze(0))
        prob = torch.sigmoid(z)[0].numpy(); uos = unknownObjectnessScoreMB(z)[0, 0].numpy()
        pred = prob[OBSTACLE_ID] > a.threshold
        size = np.maximum((prob >= 1 - a.lam).sum(0), 1)
        over = img.copy(); over[pred & gt] = (40, 200, 90); over[pred & ~gt] = (240, 80, 60); over[~pred & gt] = (250, 200, 40)
        panels = [(img, None, 'camera (LostAndFound)'), (img, uos, 'Unknown Objectness Score'),
                  (over, None, 'obstacle: hit / false alarm / missed'), (img, size, 'conformal set size (classes)')]
        for c, (base, heat, title) in enumerate(panels):
            ax = axes[r, c]; ax.imshow(base)
            if heat is not None:
                ax.imshow(heat, cmap='inferno' if c == 1 else 'viridis', alpha=0.6, vmin=0, vmax=1 if c == 1 else 3)
            ax.axis('off')
            if r == 0:
                ax.set_title(title, color=ink, fontsize=10)
    fig.tight_layout(); fig.savefig(f'{a.out}_{mode}.png', facecolor=surf); plt.close(fig)
print('saved', picks)
