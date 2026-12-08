"""The LAF benchmark rebuilds the trained network from its checkpoint and loads every tensor."""
import segmentation_models_pytorch as smp

from benchmark_laf import build, encoder_of


def deeplab(encoder: str, width: int) -> smp.DeepLabV3Plus:
    return smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights=None, classes=9, encoder_output_stride=16,
                             decoder_atrous_rates=(3, 6, 12), activation=None, encoder_depth=5, decoder_channels=width)


def test_checkpoint_architecture_is_recovered() -> None:
    # the LAF weights of the team are a DeepLabV3+ with a ResNet-101 encoder and a 512-channel decoder,
    # while train.py builds ResNet-50 / 64 channels: loaded with strict=False, 43+ tensors stayed random
    state = deeplab('resnet101', 512).state_dict()
    assert encoder_of(state) == 'resnet101'
    net = build('DeepLab', state, 9)
    net.load_state_dict(state, strict=True)
    assert encoder_of(deeplab('resnet50', 64).state_dict()) == 'resnet50'
