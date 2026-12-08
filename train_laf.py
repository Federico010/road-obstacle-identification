"""
Fine-tune a segmentation network on LostAndFound (LAF192x512) with the repository's masks and loss for a fixed
number of epochs (no model selection on the validation split, which is the benchmark), then run benchmark_laf.py.

  python train_laf.py --data LAF192x512 --out runs/unet --model Unet --epochs 30

Multi-label training as in train.py (one sigmoid per class, BoundaryAwareBCE); the obstacle channel is trainId 8.
"""
import argparse
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from data import CSDataset
from globals import LAF_COLOR2LABEL
from network import BoundaryAwareBCE
from utils import ToBMask, num_workers, unknownObjectnessScoreMB

OBSTACLE = 8


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default='LAF192x512'); p.add_argument('--out', default='runs/unet')
    p.add_argument('--model', default='Unet', choices=['Unet', 'DeepLab'])
    p.add_argument('--epochs', type=int, default=30); p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--batch', type=int, default=8)
    a = p.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    tx = v2.Compose([v2.ToImage(), v2.ToDtype(dtype=torch.float32, scale=True)])
    ty = v2.Compose([ToBMask(LAF_COLOR2LABEL, fill=0, add_map=None)])
    train = CSDataset(f'{a.data}/train', transform_x=tx, transform_y=ty)
    val = CSDataset(f'{a.data}/val', transform_x=tx, transform_y=ty)
    classes = OBSTACLE + 1
    if a.model == 'Unet':
        net = smp.Unet(encoder_name='resnet50', encoder_weights='imagenet', classes=classes, activation=None)
    else:
        net = smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights='imagenet', classes=classes, encoder_output_stride=16,
                                decoder_atrous_rates=(3, 6, 12), activation=None)
    net = net.to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=a.lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=a.epochs, power=0.9)
    loss_fn = BoundaryAwareBCE(lambda_w=3.0)
    tl = DataLoader(train, batch_size=a.batch, shuffle=True, num_workers=num_workers(4), drop_last=True)
    vl = DataLoader(val, batch_size=a.batch, num_workers=num_workers(4))
    for ep in range(a.epochs):
        net.train(); tot = 0.0
        for x, y, m in tl:
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            if torch.rand(1).item() < 0.5:                         # horizontal flip
                x, y, m = x.flip(-1), y.flip(-1), m.flip(-1)
            y = y[:, :classes]
            opt.zero_grad(); loss = loss_fn(net(x), y, m); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        net.eval(); s, l = [], []
        with torch.no_grad():
            for x, y, _ in vl:
                z = net(x.to(dev)); u = unknownObjectnessScoreMB(z)[:, 0].cpu().numpy()
                g = y[:, OBSTACLE].numpy() > 0.5; road = y[:, 1].numpy() > 0.5; roi = g | road
                s.append(u[roi]); l.append(g[roi])
        ap = average_precision_score(np.concatenate(l), np.concatenate(s))
        print(f'epoch {ep + 1}: train loss {tot / len(tl):.4f}, val obstacle AP {ap:.3f} (monitor only)', flush=True)
    torch.save(net.state_dict(), out / 'final.pth')
    print(f'saved {out / "final.pth"}')


if __name__ == '__main__':
    main()
