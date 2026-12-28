"""Unstructured global magnitude pruning and structured (intermediate-channel) pruning."""
import copy

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from models import build_model


# ---------------------------------------------------------------- unstructured
def eligible(model):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def is_reparam(model):
    return any(hasattr(m, "weight_mask") for m, _ in eligible(model))


def add_reparam(model):
    """Attach all-ones masks (needed before loading a pruned checkpoint or pruning iteratively)."""
    for m, n in eligible(model):
        if not hasattr(m, "weight_mask"):
            prune.identity(m, n)


def effective_weight(m):
    return (m.weight_orig * m.weight_mask) if hasattr(m, "weight_mask") else m.weight


@torch.no_grad()
def global_prune_to(model, target):
    """Prune so that exactly round(target * |W|) eligible weights are zero (cumulative).
    Removes only *additional* weights; already-pruned ones stay pruned."""
    add_reparam(model)
    pairs = eligible(model)
    total = sum(m.weight_mask.numel() for m, _ in pairs)
    zeros_now = sum(int((m.weight_mask == 0).sum()) for m, _ in pairs)
    n_new = int(round(target * total)) - zeros_now
    if n_new > 0:
        scores = {(m, "weight"): effective_weight(m).detach().abs() for m, _ in pairs}
        prune.global_unstructured(pairs, pruning_method=prune.L1Unstructured,
                                  importance_scores=scores, amount=n_new)
    return sparsity_report(model)


def iterative_targets(final, rounds):
    """s_k = 1 - (1 - s*)^(k/R).  Per-round fraction of *remaining* = (s_k - s_{k-1}) / (1 - s_{k-1})."""
    s = [1 - (1 - final) ** (k / rounds) for k in range(rounds + 1)]
    frac = [(s[k] - s[k - 1]) / (1 - s[k - 1]) for k in range(1, rounds + 1)]
    return s[1:], frac


@torch.no_grad()
def sparsity_report(model):
    rows, z_el, n_el = [], 0, 0
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = effective_weight(m)
            z, n = int((w == 0).sum()), w.numel()
            rows.append((name, n, z / n))
            z_el, n_el = z_el + z, n_el + n
    n_total = sum(p.numel() for p in model.parameters())   # weight_orig counts once per layer
    return dict(eligible_sparsity=z_el / n_el, total_sparsity=z_el / n_total,
                eligible_params=n_el, total_params=n_total, per_layer=rows)


class MaskGuard:
    """Snapshots masks; check() asserts masks never change and masked effective weights are 0."""
    def __init__(self, model):
        self.model = model
        self.snap = [m.weight_mask.clone() for m, _ in eligible(model)]

    @torch.no_grad()
    def check(self):
        for (m, _), s in zip(eligible(self.model), self.snap):
            assert torch.equal(m.weight_mask, s), "mask changed (weight reactivated?)"
            assert bool((effective_weight(m)[s == 0] == 0).all()), "masked weight non-zero"


def export_copy(model):
    """Copy with pruning reparametrisation removed (zeros stay as dense zeros)."""
    with torch.no_grad():   # cached `weight` is a non-leaf after a grad forward; refresh it detached
        for m, _ in eligible(model):
            if hasattr(m, "weight_mask"):
                m.weight = (m.weight_orig * m.weight_mask).detach()
    m2 = copy.deepcopy(model)
    for m, n in eligible(m2):
        if hasattr(m, "weight_mask"):
            prune.remove(m, n)
    return m2


def sparse_state_bytes(model):
    """Optional sparse encoding (COO, includes index overhead) for conv/linear weights."""
    import io
    sd = {}
    for k, v in export_copy(model).state_dict().items():
        sd[k] = v.to_sparse() if (v.dim() >= 2 and k.endswith("weight")) else v
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.getbuffer().nbytes


# ------------------------------------------------------------------ structured
@torch.no_grad()
def _prune_block_mid(block, ratio):
    old1, oldbn, old2 = block.conv1, block.bn1, block.conv2
    C = old1.out_channels
    n_keep = max(1, C - int(round(ratio * C)))
    keep = old1.weight.abs().sum((1, 2, 3)).topk(n_keep).indices.sort().values
    dev, dt = old1.weight.device, old1.weight.dtype

    c1 = nn.Conv2d(old1.in_channels, n_keep, old1.kernel_size, old1.stride, old1.padding,
                   bias=False).to(dev, dt)
    c1.weight.copy_(old1.weight[keep])
    bn = nn.BatchNorm2d(n_keep, eps=oldbn.eps, momentum=oldbn.momentum).to(dev, dt)
    bn.weight.copy_(oldbn.weight[keep]); bn.bias.copy_(oldbn.bias[keep])
    bn.running_mean.copy_(oldbn.running_mean[keep]); bn.running_var.copy_(oldbn.running_var[keep])
    bn.num_batches_tracked.copy_(oldbn.num_batches_tracked)
    c2 = nn.Conv2d(n_keep, old2.out_channels, old2.kernel_size, old2.stride, old2.padding,
                   bias=False).to(dev, dt)
    c2.weight.copy_(old2.weight[:, keep])
    block.conv1, block.bn1, block.conv2 = c1, bn, c2
    return keep, C


def structured_prune(model, ratio):
    """Physically removes `ratio` of intermediate channels in every BasicBlock (local L1 ranking).
    Returns (new_model, list of (keep_indices, original_C) per block)."""
    assert not is_reparam(model), "export unstructured masks before structured surgery"
    new = copy.deepcopy(model)
    info = [_prune_block_mid(b, ratio) for b in new.blocks()]
    new.arch = copy.deepcopy(model.arch)
    new.arch["mid_channels"] = [len(k) for k, _ in info]
    return new, info


@torch.no_grad()
def verify_structured(orig, pruned, info, device="cpu", atol=1e-4):
    """Reference = original model with removed intermediate activations zeroed after BN+ReLU.
    Must match the physically pruned model in eval mode."""
    ref = copy.deepcopy(orig).to(device).eval()
    hooks = []
    for blk, (keep, C) in zip(ref.blocks(), info):
        mask = torch.zeros(C, device=device)
        mask[keep.to(device)] = 1

        def hook(_m, _i, out, mask=mask):
            return out * mask.view(1, -1, 1, 1)
        hooks.append(blk.act1.register_forward_hook(hook))
    p = copy.deepcopy(pruned).to(device).eval()
    x = torch.randn(8, 3, 32, 32, device=device)
    # strict FP32 for the comparison: with TF32 convolutions (PyTorch default on Ampere GPUs)
    # the two mathematically equivalent networks differ by ~1e-3 and the check fails spuriously
    tf32 = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        a, b = ref(x), p(x)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
    for h in hooks:
        h.remove()
    err = (a - b).abs().max().item()
    assert err < atol, f"structured pruning mismatch: max abs err {err:.2e}"
    n0 = sum(q.numel() for q in orig.parameters())
    n1 = sum(q.numel() for q in pruned.parameters())
    assert n1 < n0, "parameter count did not decrease"
    # full forward/backward on the pruned model
    with torch.enable_grad():
        p.train()
        p(x).sum().backward()
        assert all(q.grad is not None for q in p.parameters())
    return dict(max_abs_err=err, params_before=n0, params_after=n1)


def rebuild_from_ckpt(ckpt):
    """Build a model (possibly structurally pruned / masked) and load its weights."""
    model = build_model(ckpt["arch"])
    if ckpt.get("reparam", False):
        add_reparam(model)
    model.load_state_dict(ckpt["model"])
    return model
