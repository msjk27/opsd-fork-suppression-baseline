"""CPU tests for the hesitation-floor target (research/floor.py) and its chunked-loss hook.

The formula tests need only torch; the chunked-loss and config tests need trl/transformers/datasets
and are skipped in the torch-only CI."""
import importlib.util
import pathlib
import unittest

import torch
from torch.nn.functional import log_softmax

from research.floor import entropy, floor_target, mix_floor, protect_mass, temp_floor

HAS_STACK = all(importlib.util.find_spec(m) for m in ("trl", "transformers", "datasets"))
if HAS_STACK:  # opsd/__init__ imports the trainer stack
    from opsd.chunked_loss import chunked_jsd
PRECHECK = pathlib.Path(__file__).resolve().parents[2] / "experiments" / "precheck_vp" / "metrics.py"


def rand_logp(*shape, scale=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return log_softmax(torch.randn(*shape, generator=g) * scale, -1)


class FloorFormula(unittest.TestCase):
    def test_goal_reached_only_where_teacher_is_sharper(self):
        t, s = rand_logp(64, 500, seed=1), rand_logp(64, 500, seed=2)
        for kappa in (0.5, 1.0):
            goal = entropy(t) + kappa * (entropy(s) - entropy(t))
            need = entropy(t) < goal
            q, w = mix_floor(t, s, kappa)
            self.assertTrue(torch.all(entropy(q)[need] >= goal[need] - 2e-3))
            self.assertTrue(torch.all(w[~need] == 0))
            self.assertTrue(torch.allclose(q[~need].exp(), t[~need].exp(), atol=1e-6))
            qt, tau = temp_floor(t, s, kappa)
            self.assertTrue(torch.allclose(entropy(qt)[need], goal[need], atol=2e-3))
            self.assertTrue(torch.all(qt.argmax(-1) == t.argmax(-1)))  # tempering keeps the teacher's ranking
            self.assertTrue(torch.allclose(q.exp().sum(-1), torch.ones(64), atol=1e-5))

    def test_protect_mass(self):
        t, s = rand_logp(16, 300, seed=3), rand_logp(16, 300, seed=4)
        V = torch.arange(10)
        q = protect_mass(t, s, V).exp()
        self.assertTrue(torch.allclose(q.sum(-1), torch.ones(16), atol=1e-5))
        self.assertTrue(torch.all(q[:, V].sum(-1) >= torch.maximum(t.exp()[:, V].sum(-1), s.exp()[:, V].sum(-1)) - 1e-5))
        r_t = t.exp()[:, 20] / t.exp()[:, 30]
        r_q = q[:, 20] / q[:, 30]
        self.assertTrue(torch.allclose(r_t, r_q, rtol=1e-3))

    def test_sub_chunking_is_exact(self):
        t, s = rand_logp(2, 50, 400, seed=5), rand_logp(2, 50, 400, seed=6)
        for mode in ("mix", "temp"):
            a = floor_target(s, t, mode=mode, kappa=1.0, sub=7)
            b = floor_target(s, t, mode=mode, kappa=1.0, sub=50)
            self.assertTrue(torch.allclose(a, b, atol=1e-6))

    @unittest.skipUnless(PRECHECK.exists(), "pre-check scripts not present")
    def test_matches_precheck_definitions(self):
        spec = importlib.util.spec_from_file_location("precheck_metrics", PRECHECK)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        t, s = rand_logp(32, 600, seed=7), rand_logp(32, 600, seed=8)
        V = torch.arange(25)
        for kappa in (0.5, 1.0):
            self.assertTrue(torch.allclose(mix_floor(t, s, kappa)[0], m.mix_floor(t, s, kappa=kappa)[0], atol=1e-6))
            self.assertTrue(torch.allclose(temp_floor(t, s, kappa)[0], m.entropy_floor(t, s, kappa=kappa)[0], atol=1e-6))
        self.assertTrue(torch.allclose(protect_mass(t, s, V), m.protect(t, s, V), atol=1e-6))
        self.assertTrue(torch.allclose(floor_target(s.unsqueeze(0), t.unsqueeze(0), "mix", 1.0, verify_ids=V)[0],
                                       m.mix_floor(m.protect(t, s, V), s, kappa=1.0)[0], atol=1e-5))


@unittest.skipUnless(HAS_STACK, "needs trl/transformers/datasets")
class ChunkedHook(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(9)
        self.s = torch.randn(2, 40, 300, generator=g)
        self.t = torch.randn(2, 40, 300, generator=g) * 2
        self.ids = torch.randint(0, 300, (2, 40), generator=g)

    def test_identity_target_equals_vanilla(self):
        s1 = self.s.clone().requires_grad_()
        s2 = self.s.clone().requires_grad_()
        a = chunked_jsd(s1, self.t, self.ids, 0.5, 1.0, 1.0, chunk=16)[0]
        b = chunked_jsd(s2, self.t, self.ids, 0.5, 1.0, 1.0, chunk=16, target_fn=lambda sl, tl: tl)[0]
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
        a.sum().backward(); b.sum().backward()
        self.assertTrue(torch.allclose(s1.grad, s2.grad, atol=1e-5))

    def test_floor_hook_equals_precomputed_target(self):
        s1 = self.s.clone().requires_grad_()
        s2 = self.s.clone().requires_grad_()
        fn = lambda sl, tl: floor_target(sl, tl, mode="mix", kappa=0.5, sub=8)
        a = chunked_jsd(s1, self.t, self.ids, 0.5, 1.0, 1.0, chunk=16, target_fn=fn)[0]
        P = floor_target(log_softmax(self.s, -1), log_softmax(self.t, -1), mode="mix", kappa=0.5)
        b = chunked_jsd(s2, P, self.ids, 0.5, 1.0, 1.0, chunk=16)[0]
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
        a.sum().backward(); b.sum().backward()
        self.assertTrue(torch.allclose(s1.grad, s2.grad, atol=1e-5))  # the target is a constant (no grad through s)


@unittest.skipUnless(HAS_STACK, "needs trl/transformers/datasets")
class FloorConfig(unittest.TestCase):
    def test_validation(self):
        from opsd.config import DistilConfig
        kw = dict(output_dir="/tmp/floor-test", chunked_loss=True, research_target="floor", report_to=[], bf16=False)
        DistilConfig(**kw)
        with self.assertRaises(ValueError):
            DistilConfig(**{**kw, "floor_mode": "bad"})
        with self.assertRaises(ValueError):
            DistilConfig(**{**kw, "floor_kappa": 0.0})
        with self.assertRaises(ValueError):
            DistilConfig(**{**kw, "chunked_loss": False})


if __name__ == "__main__":
    unittest.main()
