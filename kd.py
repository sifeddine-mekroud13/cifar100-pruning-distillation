"""Temperature-scaled knowledge distillation (Hinton et al., 2015).

L = (1 - alpha) * CE(y, z_s) + alpha * T^2 * KL( p^T(z_t) || p^T(z_s) )

Gradient of the scaled KL term w.r.t. student logit z_s,i (per sample):
    d/dz_s,i [T^2 KL] = T * (p^T_i(z_s) - p^T_i(z_t))
With batchmean reduction this is divided by the batch size B.
For large T, p^T_i(z) ~ 1/N + (z_i - mean(z)) / (N T), so the gradient tends to
(z_s,i - z_t,i) / N (zero-mean logits): logit matching. The T^2 factor keeps the
gradient magnitude roughly independent of T, so alpha keeps the same meaning.
"""
import torch.nn.functional as F


def kd_loss(student_logits, teacher_logits, y, T, alpha):
    zs, zt = student_logits.float(), teacher_logits.float()     # loss in fp32 even under AMP
    hard = F.cross_entropy(zs, y)
    if alpha == 0:
        return hard
    log_ps = F.log_softmax(zs / T, dim=1)                       # student log-probs at T
    log_pt = F.log_softmax(zt / T, dim=1)                       # teacher log-probs at T
    # F.kl_div(input=log q, target=log p, log_target=True) = sum p (log p - log q) = KL(p || q)
    soft = F.kl_div(log_ps, log_pt, reduction="batchmean", log_target=True)
    return (1 - alpha) * hard + alpha * (T * T) * soft
