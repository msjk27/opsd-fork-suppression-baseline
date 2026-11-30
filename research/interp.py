"""Size control for the PMI target (purified-opsd/SPEC_fork.md §7 and §12, arm C1), opt-in via ``research_target=interp``.

Geometric interpolation between the frozen base and the privileged teacher, both from the frozen initial model
(the trainer's ``ref_model``) on the same student completion:

* teacher pi_T(. | q, r): the usual OPSD teacher prompt (problem + privileged solution)
* base    pi_0(. | q):    the student prompt (problem only)

    log P = log_softmax(log pi_0 + lam * (log pi_T - log pi_0))

lam = 1 is vanilla OPSD and lam = 0 is the base. The teacher's direction is kept and only its size shrinks, so that
KL(P || base) can be matched to the PMI target's. No reference probe, no centering, no clipping: two frozen forwards.
"""
import torch
from torch.nn.functional import log_softmax

STAT_KEYS = ("kl_target_base", "kl_teacher_base", "kl_target_teacher", "top1_target_eq_teacher", "top1_target_eq_base")


@torch.no_grad()
def interp_target_chunk(teacher_logits, base_logits, temperature=1.0, lam=1.0):
    """float32 log P_target for one chunk [B, C, V] plus the teacher and base log-probs for diagnostics."""
    t = log_softmax(teacher_logits.float() / temperature, dim=-1)
    b = log_softmax(base_logits.float() / temperature, dim=-1)
    target = log_softmax(b + lam * (t - b), dim=-1)
    return target, t, b


@torch.no_grad()
def interp_target_inplace(teacher_logits, base_logits, mask, temperature=1.0, lam=1.0, chunk=512):
    """Write bf16 log P_target into ``teacher_logits`` chunk by chunk and return (it, stats).

    Same contract as ``research.pmi.pmi_target_inplace``: the JSD that follows receives P_target as "teacher logits"
    with temperature 1. ``mask`` [B, C] selects loss positions for the stats.
    """
    sums = {k: torch.zeros((), device=teacher_logits.device, dtype=torch.float64) for k in STAT_KEYS}
    n_tok = mask.sum().double()
    for i in range(0, teacher_logits.size(1), chunk):
        sl = slice(i, i + chunk)
        target, t, b = interp_target_chunk(teacher_logits[:, sl], base_logits[:, sl], temperature, lam)
        m = mask[:, sl].to(target.dtype)
        p = target.exp()
        pt = t.exp()
        sums["kl_target_base"] += ((p * (target - b)).sum(-1) * m).sum().double()
        sums["kl_teacher_base"] += ((pt * (t - b)).sum(-1) * m).sum().double()
        sums["kl_target_teacher"] += ((p * (target - t)).sum(-1) * m).sum().double()
        top = target.argmax(-1)
        sums["top1_target_eq_teacher"] += ((top == t.argmax(-1)).to(m.dtype) * m).sum().double()
        sums["top1_target_eq_base"] += ((top == b.argmax(-1)).to(m.dtype) * m).sum().double()
        teacher_logits[:, sl] = target.to(teacher_logits.dtype)
        del target, t, b, p, pt
    stats = {k: (v / n_tok.clamp(min=1.0)).float() for k, v in sums.items()}
    return teacher_logits, stats
