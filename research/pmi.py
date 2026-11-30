"""Purified OPSD PMI target (Shen et al., arXiv 2607.02234, Eq. 13-18), opt-in via ``research_target=pmi``.

All three distributions come from the frozen initial model (the trainer's ``ref_model``) on the same student
completion, under different prompts:

* teacher  pi_T(. | q, r): the usual OPSD teacher prompt (problem + privileged solution)
* ref probe pi_ref(. | r): the teacher prompt with the problem removed (``ref_prompt``)
* base     pi_0(. | q):    the student prompt (problem only)

    delta    = log pi_T - log pi_ref                    (what the problem adds on top of the reference)
    delta    = delta - mean_vocab(delta)                (centering; irrelevant without clipping)
    delta    = c * tanh(delta / c)                      (soft clip, c = 10)
    log P    = log_softmax(log pi_0 + delta / beta)     (beta = 1)

The student is then trained with the unchanged team loss (generalized JSD, alpha=0.5) against P instead of pi_T.
"""
import torch
from torch.nn.functional import log_softmax

STAT_KEYS = ("kl_target_base", "kl_teacher_base", "kl_target_teacher", "clip_frac",
             "top1_target_eq_teacher", "top1_target_eq_base")


def default_ref_template(teacher_template):
    """Reference-only probe template: the teacher template with the leading problem slot removed.

    Only the exact team/upstream layout ``{prompt}\\n\\n...`` is accepted, so a different teacher template cannot
    silently produce a probe that still contains the problem or drops part of the reference.
    """
    head = "{prompt}\n\n"
    if not teacher_template.startswith(head) or "{prompt}" in teacher_template[len(head):]:
        raise ValueError("Cannot derive the PMI reference probe from this teacher_prompt_template; "
                         "pass --ref_prompt_template explicitly")
    return teacher_template[len(head):]


@torch.no_grad()
def pmi_target_chunk(teacher_logits, ref_logits, base_logits, temperature=1.0, beta=1.0, clip=10.0, center=True):
    """float32 log P_target for one chunk [B, C, V] plus the intermediate log-probs for diagnostics."""
    t = log_softmax(teacher_logits.float() / temperature, dim=-1)
    r = log_softmax(ref_logits.float() / temperature, dim=-1)
    b = log_softmax(base_logits.float() / temperature, dim=-1)
    delta = t - r
    del r
    if center:
        delta = delta - delta.mean(dim=-1, keepdim=True)
    clipped = None
    if clip:
        clipped = delta.abs() > clip  # |delta| beyond c is compressed hard by tanh (> 24% shrink)
        delta = clip * torch.tanh(delta / clip)
    target = log_softmax(b + delta / beta, dim=-1)
    return target, t, b, clipped


@torch.no_grad()
def pmi_target_inplace(teacher_logits, ref_logits, base_logits, mask, temperature=1.0, beta=1.0, clip=10.0,
                       center=True, chunk=512):
    """Write bf16 log P_target into ``teacher_logits`` chunk by chunk and return (it, stats).

    The JSD that follows receives P_target as "teacher logits" with temperature 1, so log_softmax leaves it unchanged
    up to the same bf16 rounding the vanilla teacher log-probs get. ``mask`` [B, C] selects loss positions for stats.
    """
    sums = {k: torch.zeros((), device=teacher_logits.device, dtype=torch.float64) for k in STAT_KEYS}
    n_tok = mask.sum().double()
    for i in range(0, teacher_logits.size(1), chunk):
        sl = slice(i, i + chunk)
        target, t, b, clipped = pmi_target_chunk(teacher_logits[:, sl], ref_logits[:, sl], base_logits[:, sl],
                                                 temperature, beta, clip, center)
        m = mask[:, sl].to(target.dtype)
        p = target.exp()
        pt = t.exp()
        sums["kl_target_base"] += ((p * (target - b)).sum(-1) * m).sum().double()
        sums["kl_teacher_base"] += ((pt * (t - b)).sum(-1) * m).sum().double()
        sums["kl_target_teacher"] += ((p * (target - t)).sum(-1) * m).sum().double()
        if clipped is not None:
            sums["clip_frac"] += (clipped.float().mean(-1) * m).sum().double()
        top = target.argmax(-1)
        sums["top1_target_eq_teacher"] += ((top == t.argmax(-1)).to(m.dtype) * m).sum().double()
        sums["top1_target_eq_base"] += ((top == b.argmax(-1)).to(m.dtype) * m).sum().double()
        teacher_logits[:, sl] = target.to(teacher_logits.dtype)
        del target, t, b, p, pt, clipped
    stats = {k: (v / n_tok.clamp(min=1.0)).float() for k, v in sums.items()}
    return teacher_logits, stats
