"""Forward/backward of the three segmentation networks and the boundary-aware loss."""
import pytest
import segmentation_models_pytorch as smp
import torch
import torchvision

import network
from network import FCN, BoundaryAwareBCE, FCNParams

NUM_CLS = 21  # 19 Cityscapes classes + void + objectness, as in train.py


def build(name, monkeypatch):
    if name == "FCN":
        # no download in the tests: random VGG19 instead of the ImageNet weights
        vgg19 = torchvision.models.vgg19
        monkeypatch.setattr(network.models, "vgg19", lambda weights=None: vgg19(weights=None))
        return FCN(params=FCNParams(NUM_CLS))
    if name == "Unet":
        return smp.Unet(encoder_name="resnet50", encoder_weights=None, classes=NUM_CLS,
                        activation=None, encoder_depth=5)
    return smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, classes=NUM_CLS,
                             encoder_output_stride=16, decoder_atrous_rates=(3, 6, 12),
                             activation=None, encoder_depth=5, decoder_channels=64,
                             decoder_aspp_dropout=0.3)


@pytest.mark.parametrize("name", ["FCN", "Unet", "DeepLab"])
def test_forward_backward(name, monkeypatch):
    torch.manual_seed(0)
    model = build(name, monkeypatch)
    x = torch.rand(2, 3, 192, 512)  # the 512x192 training resolution (batch 2 for BatchNorm)
    y = (torch.rand(2, NUM_CLS, 192, 512) > 0.9).float()
    out = model(x)
    if isinstance(out, dict):
        out = out["out"]
    assert out.shape == (2, NUM_CLS, 192, 512)
    loss = BoundaryAwareBCE(lambda_w=3.0)(out, y, torch.zeros(2, 192, 512))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_boundary_term_weights_edges():
    loss_fn = BoundaryAwareBCE(lambda_w=3.0)
    target = torch.zeros(1, 1, 16, 16)
    target[..., 4:12, 4:12] = 1
    edge = loss_fn._extract_boundary(target)
    assert edge.sum() == 28                 # the 8x8 square has a 1-pixel ring of 28 pixels
    assert edge[..., 7, 7] == 0             # interior is not boundary
    pred = torch.zeros(1, 1, 16, 16)
    plain = loss_fn(pred, target, torch.zeros(1, 16, 16))
    weighted = loss_fn(pred, target, edge[:, 0])
    assert weighted > plain                 # errors on edges cost more
