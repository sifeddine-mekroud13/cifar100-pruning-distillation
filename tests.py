"""Correctness checks required by the lab. Run: python tests.py  (CPU is fine, ~1 min)."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import gpu_augment
from kd import kd_loss
from models import build_model
from prune_utils import (MaskGuard, export_copy, global_prune_to, iterative_targets,
                         sparsity_report, structured_prune, verify_structured)

torch.manual_seed(0)


def test_shapes():
    for arch in ("teacher", "student"):
        m = build_model(arch)
        out = m(torch.randn(4, 3, 32, 32))
        assert out.shape == (4, 100)
        print(f"  {arch}: output {tuple(out.shape)}, params {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M")


def test_augment():
    x = torch.rand(6, 3, 32, 32)
    g = torch.Generator().manual_seed(1)
    y = gpu_augment(x, g)
    assert y.shape == x.shape
    # every output must equal a shifted (and possibly flipped) crop of the zero-padded input
    xp = F.pad(x, (4, 4, 4, 4))
    for b in range(6):
        ok = any(torch.equal(y[b], c) or torch.equal(y[b], c.flip(2))
                 for i in range(9) for j in range(9) for c in [xp[b, :, i:i + 32, j:j + 32]])
        assert ok


def test_kd():
    B, N = 16, 100
    zs = torch.randn(B, N, requires_grad=True)
    y = torch.randint(0, N, (B,))
    # identical logits -> KL ~ 0
    assert kd_loss(zs, zs.detach(), y, 4.0, 1.0).abs().item() < 1e-6
    # alpha = 0 -> plain CE
    assert torch.allclose(kd_loss(zs, torch.randn(B, N), y, 4.0, 0.0), F.cross_entropy(zs, y))
    # analytic gradient of T^2 KL: T (p_s - p_t) / B
    for T in (1.0, 2.0, 4.0, 8.0):
        zt = torch.randn(B, N) * 3
        z = zs.detach().clone().requires_grad_(True)
        kd_loss(z, zt, y, T, 1.0).backward()
        g_ref = T * (F.softmax(z.detach() / T, 1) - F.softmax(zt / T, 1)) / B
        assert torch.allclose(z.grad, g_ref, atol=1e-6), T
    # teacher frozen: no gradients, BN stats unchanged even while student trains
    teacher, student = build_model("student"), build_model("student")
    teacher.eval(); teacher.requires_grad_(False)
    bn0 = [b.running_mean.clone() for b in teacher.modules() if isinstance(b, nn.BatchNorm2d)]
    student.train()
    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        zt = teacher(x)
    kd_loss(student(x), zt, torch.randint(0, 100, (8,)), 4.0, 0.5).backward()
    assert all(p.grad is None for p in teacher.parameters())
    bn1 = [b.running_mean for b in teacher.modules() if isinstance(b, nn.BatchNorm2d)]
    assert all(torch.equal(a, b) for a, b in zip(bn0, bn1))


def test_unstructured():
    m = build_model("student")
    rep = global_prune_to(m, 0.7)
    assert abs(rep["eligible_sparsity"] - 0.7) < 1e-6
    # iterative: exact cumulative targets, final = s*
    m2 = build_model("student")
    targets, frac = iterative_targets(0.9, 5)
    for t in targets:
        r = global_prune_to(m2, t)
        assert abs(r["eligible_sparsity"] - t) < 1e-6
    assert abs(targets[-1] - 0.9) < 1e-12
    print(f"  iterative 90%: cumulative {[round(t, 4) for t in targets]}, per-round of remaining {round(frac[0], 4)}")
    # masks survive SGD (momentum + weight decay) and never reactivate
    guard = MaskGuard(m2)
    opt = torch.optim.SGD(m2.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    for _ in range(5):
        opt.zero_grad()
        F.cross_entropy(m2(torch.randn(4, 3, 32, 32)), torch.randint(0, 100, (4,))).backward()
        opt.step()
        m2(torch.randn(1, 3, 32, 32))       # refresh effective weights
        guard.check()
    # export keeps zeros, removes reparametrisation
    e = export_copy(m2)
    assert not any(hasattr(mod, "weight_mask") for mod in e.modules())
    assert abs(sparsity_report(e)["eligible_sparsity"] - 0.9) < 1e-6


def test_structured():
    for arch in ("student", "teacher"):
        m = build_model(arch)
        m.train()
        for _ in range(3):                  # non-trivial BN running stats
            m(torch.randn(16, 3, 32, 32))
        for r in (0.25, 0.5, 0.75):
            p, info = structured_prune(m, r)
            res = verify_structured(m, p, info)
            assert p(torch.randn(2, 3, 32, 32)).shape == (2, 100)
        print(f"  {arch} 75%: params {res['params_before'] / 1e6:.2f} M -> {res['params_after'] / 1e6:.2f} M, "
              f"max err {res['max_abs_err']:.1e}")


if __name__ == "__main__":
    for t in (test_shapes, test_augment, test_kd, test_unstructured, test_structured):
        print(t.__name__)
        t()
        print("  ok")
    print("ALL TESTS PASSED")
