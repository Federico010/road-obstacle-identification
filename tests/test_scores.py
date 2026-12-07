"""Unknown Objectness Score and the conformal set-valued classifier (LASC)."""
import torch

from utils import lasc, unknownObjectnessScore, unknownObjectnessScoreMB

BIG = 8.0  # logit giving a sigmoid of ~0.9997


def logits(known_on, obj_on, C=5, H=4, W=6):
    """Logits [1, C, H, W]: known class 0 on/off, last channel = objectness."""
    z = torch.full((1, C, H, W), -BIG)
    if known_on:
        z[:, 0] = BIG
    z[:, -1] = BIG if obj_on else -BIG
    return z


def test_uos_high_only_for_unknown_objects():
    unknown = unknownObjectnessScore(logits(False, True))
    known_obj = unknownObjectnessScore(logits(True, True))
    road = unknownObjectnessScore(logits(True, False))
    assert unknown.shape == (1, 4, 6)
    assert unknown.min() > 0.99           # object that is no known class
    assert known_obj.max() < 1e-3         # object of a known class (e.g. a car)
    assert road.max() < 1e-3              # known class, not an object


def test_uos_batch_matches_single():
    z = torch.randn(3, 6, 8, 10)
    mb = unknownObjectnessScoreMB(z)
    assert mb.shape == (3, 1, 8, 10)
    for b in range(3):
        assert torch.allclose(mb[b], unknownObjectnessScore(z[b:b + 1]), atol=1e-6)
    assert mb.min() >= 0 and mb.max() <= 1


def test_lasc_sets_nonempty_and_nested():
    torch.manual_seed(0)
    z = torch.randn(2, 7, 5, 5) * 3
    prev = None
    for lam in [0.0, 0.2, 0.5, 0.8, 0.95, 1.0]:
        s = lasc(z, lam)
        assert s.shape == z.shape
        assert (s.sum(1) >= 1).all()                       # never an empty set
        top1 = torch.nn.functional.one_hot(z.argmax(1), 7).permute(0, 3, 1, 2)
        assert (s >= top1).all()                           # always contains the top-1 class
        if prev is not None:
            assert (s >= prev).all()                       # larger lambda -> larger sets
        prev = s
    assert (lasc(z, 1.0) == 1).all()                       # lambda = 1 -> every class
