"""Hesitation floor target (purified-opsd/SPEC_fork.md §9-10), opt-in via ``research_target=floor``.

Wherever the privileged teacher is more certain than the student, the target is made no more certain than
    goal = H(t) + kappa * (H(s) - H(t))
while keeping the teacher's direction elsewhere. The student distribution s is the current student, detached.

* mode "mix":  q = (1 - w) p_t + w p_s with the smallest w reaching the goal (restores the student's own candidates)
* mode "temp": q = softmax(log p_t / tau), tau >= 1 reaching the goal (flattens the teacher)
* protect_verify: before the floor, the total mass of verification tokens (team self-correction words) is kept at
  max(teacher, student); see ``protect_mass``.

Compute equals vanilla OPSD (one teacher forward); the per-position search is ~20 vocabulary-wide passes.
"""
import math

import torch
from torch.nn.functional import log_softmax

VERIFY_WORDS = ["wait", "hmm", "maybe", "however", "verify", "check", "reconsider", "backtrack"]


def verify_token_ids(tok):
    """Single-token case/leading-space variants of the team self-correction proxy words."""
    ids = set()
    for w in VERIFY_WORDS:
        for v in {w, w.capitalize()}:
            for s in (v, " " + v):
                t = tok.encode(s, add_special_tokens=False)
                if len(t) == 1:
                    ids.add(t[0])
    return sorted(ids)


def entropy(logp):
    return -(logp.exp() * logp).sum(-1)


def protect_mass(t, s, V):
    """Keep the total mass of V at max(sum_V p_t, sum_V p_s); split inside V by max(p_t, p_s); others keep t's ratios."""
    pt, ps = t.exp(), s.exp()
    tv = pt[..., V]
    w = torch.maximum(tv, ps[..., V])
    M = torch.maximum(tv.sum(-1, keepdim=True), ps[..., V].sum(-1, keepdim=True))
    q = pt * ((1 - M).clamp_min(0) / (1 - tv.sum(-1, keepdim=True)).clamp_min(1e-12))
    q[..., V] = w * (M / w.sum(-1, keepdim=True).clamp_min(1e-30))
    q = q / q.sum(-1, keepdim=True)
    return q.clamp_min(1e-30).log()


def mix_floor(t, s, kappa=1.0, iters=20):
    """H(q) is concave in w with H(1) = H(s) >= goal, so {w : H >= goal} = [w*, 1]; bisection returns w*."""
    pt, ps = t.exp(), s.exp()
    Ht = entropy(t)
    goal = Ht + kappa * (entropy(s) - Ht)
    need = Ht < goal
    lo, hi = torch.zeros_like(Ht), torch.ones_like(Ht)
    for _ in range(iters):
        mid = (lo + hi) / 2
        q = (1 - mid).unsqueeze(-1) * pt + mid.unsqueeze(-1) * ps
        up = -(q * q.clamp_min(1e-30).log()).sum(-1) < goal
        lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
    w = torch.where(need, hi, torch.zeros_like(hi))
    q = (1 - w).unsqueeze(-1) * pt + w.unsqueeze(-1) * ps
    return q.clamp_min(1e-30).log(), w


def temp_floor(t, s, kappa=1.0, iters=20, tau_max=100.0):
    Ht = entropy(t)
    goal = Ht + kappa * (entropy(s) - Ht)
    need = Ht < goal
    lo, hi = torch.zeros_like(Ht), torch.full_like(Ht, math.log(tau_max))
    for _ in range(iters):
        mid = (lo + hi) / 2
        up = entropy(log_softmax(t / mid.exp().unsqueeze(-1), -1)) < goal
        lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
    tau = torch.where(need, ((lo + hi) / 2).exp(), torch.ones_like(Ht))
    return log_softmax(t / tau.unsqueeze(-1), -1), tau


@torch.no_grad()
def floor_target(s_logp, t_logp, mode="mix", kappa=1.0, verify_ids=None, sub=128, stats=None):
    """float32 log P_target with the shape of t_logp [..., C, V], computed ``sub`` positions at a time.

    ``stats`` (dict) accumulates the number of positions, how many were floored and the sum of w (mix) or tau (temp).
    """
    out = torch.empty(t_logp.shape, dtype=torch.float32, device=t_logp.device)
    C = t_logp.size(-2)
    for i in range(0, C, sub):
        t = t_logp[..., i:i + sub, :].float()
        s = s_logp[..., i:i + sub, :].float()
        if verify_ids is not None:
            t = protect_mass(t, s, verify_ids)
        if mode == "mix":
            q, k = mix_floor(t, s, kappa)
            on = k > 0
        elif mode == "temp":
            q, k = temp_floor(t, s, kappa)
            on = k > 1
        else:
            raise ValueError(f"unknown floor mode {mode!r}")
        out[..., i:i + sub, :] = q
        if stats is not None:
            stats["n"] = stats.get("n", 0) + k.numel()
            stats["floored"] = stats.get("floored", 0) + int(on.sum())
            stats["strength"] = stats.get("strength", 0.0) + float(k[on].sum())
        del t, s, q
    return out
