"""Conformal risk control on synthetic, deliberately over-confident predictions.

The calibrated lambda must bring the miscoverage on *new* images below alpha,
while the plain top-1 prediction misses far more pixels.
"""
import numpy as np
import torch

from utils import calibration2, lasc, miscoverage_loss

C, H, W = 6, 16, 16


def make_split(n, seed):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, C, (n, H, W), generator=g)
    z = torch.randn(n, C, H, W, generator=g) * 2.0
    z += 2.5 * torch.nn.functional.one_hot(y, C).permute(0, 3, 1, 2)  # signal on the true class
    Y = torch.nn.functional.one_hot(y, C).permute(0, 3, 1, 2).long()
    return z, Y


def test_miscoverage_loss():
    Y = torch.nn.functional.one_hot(torch.randint(0, C, (H, W)), C).permute(2, 0, 1).long()
    assert miscoverage_loss(Y, Y) == 0.0
    assert miscoverage_loss(torch.ones_like(Y), Y) == 0.0
    assert miscoverage_loss(torch.zeros_like(Y), Y) == 1.0


def test_calibrated_sets_cover_new_images():
    alpha = 0.10
    z_cal, Y_cal = make_split(200, seed=1)
    z_test, Y_test = make_split(200, seed=2)

    def miscoverage(z, Y, lam):
        return float(np.mean([miscoverage_loss(s, y) for s, y in zip(lasc(z, lam), Y)]))

    top1 = miscoverage(z_test, Y_test, 0.0)
    lam = calibration2(z_cal, Y_cal, alpha=alpha, B=1.0, loss_fn=miscoverage_loss,
                       verbose=False, num_points=200)
    test = miscoverage(z_test, Y_test, lam)
    mean_set = float(lasc(z_test, lam).sum(1).float().mean())

    assert top1 > 0.2               # the raw prediction is over-confident
    assert 0.0 < lam < 1.0          # a non-trivial threshold was found
    assert test <= alpha + 0.01     # guarantee holds on unseen images
    assert mean_set < C             # sets are still informative
