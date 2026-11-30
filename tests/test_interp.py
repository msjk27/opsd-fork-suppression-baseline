"""CPU tests for the C1 size-control target (research/interp.py and its trainer hook), README.md B12.

    log P = log_softmax(log pi_0 + lambda * (log pi_T - log pi_0))

The formula tests need only torch. The trainer/config tests need the training stack and are skipped without it.
"""
import tempfile
import unittest

import torch
from torch.nn.functional import log_softmax

from research.interp import interp_target_inplace
from tests import test_pmi as _pmi  # module import, so the PMI test classes are not collected here a second time
from tests.test_pmi import HAS_STACK, literal_jsd, rand


def literal_interp(t, b, tau=1.0, lam=1.0):
    """The interpolation in float64, no chunking."""
    lt, lb = log_softmax(t.double() / tau, -1), log_softmax(b.double() / tau, -1)
    return log_softmax(lb + lam * (lt - lb), -1)


class InterpFormulaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_matches_literal_formula(self):
        for tau, lam, chunk in [(1.0, 0.64, 4), (1.0, 0.3, 1), (0.7, 1.5, 1000), (1.3, 0.9, 3)]:
            t, b = rand(scale=8.0), rand()
            got, _ = interp_target_inplace(t.clone(), b, torch.ones(2, 9, dtype=torch.bool), tau, lam, chunk)
            self.assertTrue(torch.allclose(got.double(), literal_interp(t, b, tau, lam), atol=1e-5))

    def test_endpoints_are_teacher_and_base(self):
        t, b = rand(scale=5.0), rand()
        m = torch.ones(2, 9, dtype=torch.bool)
        one, s1 = interp_target_inplace(t.clone(), b, m, lam=1.0)
        self.assertTrue(torch.allclose(one, log_softmax(t, -1), atol=1e-5))
        self.assertLess(abs(s1["kl_target_teacher"].item()), 1e-6)
        self.assertEqual(s1["top1_target_eq_teacher"].item(), 1.0)
        zero, s0 = interp_target_inplace(t.clone(), b, m, lam=1e-12)
        self.assertTrue(torch.allclose(zero, log_softmax(b, -1), atol=1e-5))
        self.assertLess(abs(s0["kl_target_base"].item()), 1e-6)

    def test_kl_to_base_grows_with_lambda(self):
        t, b = rand(scale=5.0), rand()
        m = torch.ones(2, 9, dtype=torch.bool)
        kls = [interp_target_inplace(t.clone(), b, m, lam=lam)[1]["kl_target_base"].item() for lam in (0.3, 0.64, 1.0)]
        self.assertTrue(kls[0] < kls[1] < kls[2])

    def test_writes_into_teacher_buffer(self):
        t, b = rand().bfloat16(), rand().bfloat16()
        buf = t.clone()
        got, _ = interp_target_inplace(buf, b, torch.ones(2, 9, dtype=torch.bool), lam=0.64, chunk=4)
        self.assertEqual(got.data_ptr(), buf.data_ptr())
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(got.double(), literal_interp(t, b, lam=0.64), atol=0.1))  # bf16 rounding only

    def test_stats_use_mask_only(self):
        t, b = rand(), rand()
        mask = torch.zeros(2, 9, dtype=torch.bool)
        mask[0, :3] = True
        _, s1 = interp_target_inplace(t.clone(), b, mask, lam=0.64)
        t2 = t.clone()
        t2[:, 3:] = torch.randn_like(t2[:, 3:]) * 30
        t2[1] = torch.randn_like(t2[1]) * 30
        _, s2 = interp_target_inplace(t2, b, mask, lam=0.64)
        for k in s1:
            self.assertAlmostEqual(s1[k].item(), s2[k].item(), places=5)


@unittest.skipUnless(HAS_STACK, "needs trl/transformers/datasets")
class InterpTrainerHookTests(_pmi.PMITrainerHookTests):
    """The chunked trainer path with research_target=interp on a tiny Qwen3 (reuses the PMI test fixtures)."""

    LAM = 0.64
    # The inherited PMI tests already run in PMITrainerHookTests; do not run them twice.
    test_vanilla_path_unchanged = None
    test_pmi_loss_and_gradient_match_literal = None
    test_pmi_with_ref_equal_teacher_trains_toward_base = None

    def fake_self(self, target):
        from types import MethodType

        fake = super().fake_self(target)
        fake.args.interp_lambda = self.LAM
        fake._interp_target_logits = MethodType(self.cls._interp_target_logits, fake)
        return fake

    def literal_interp_loss(self, lam):
        losses = []
        for e in self.examples:
            def logps(model, prompt):
                with torch.set_grad_enabled(model is self.student):
                    out = model(input_ids=torch.cat([prompt, e["comp"]])[None]).logits[0, len(prompt) - 1:-1]
                return out.double()
            s = log_softmax(logps(self.student, e["prompt"]), -1)
            t = literal_interp(logps(self.frozen, e["teacher"]), logps(self.frozen, e["prompt"]), lam=lam)
            per_tok = literal_jsd(s, t, 0.5)
            losses.append(per_tok[torch.arange(len(e["comp"])) >= 3].mean())
        return torch.stack(losses).mean()

    def test_interp_loss_and_gradient_match_literal(self):
        fake = self.fake_self("interp")
        got = self.cls._compute_loss_chunked(fake, self.student, self.batch())
        g_got = torch.autograd.grad(got, list(self.student.parameters()))
        want = self.literal_interp_loss(self.LAM)
        g_want = torch.autograd.grad(want, list(self.student.parameters()))
        self.assertAlmostEqual(got.item(), want.item(), places=5)
        for a, b in zip(g_got, g_want):
            self.assertTrue(torch.allclose(a.double(), b.double(), atol=1e-6))
        self.assertTrue(all(p.grad is None for p in self.frozen.parameters()))
        for k in ("kl_target_base", "kl_teacher_base", "kl_target_teacher",
                  "top1_target_eq_teacher", "top1_target_eq_base"):
            self.assertEqual(len(fake._metrics["train"][f"interp/{k}"]), 1)

    def test_interp_lambda_one_equals_vanilla(self):
        fake = self.fake_self("interp")
        fake.args.interp_lambda = 1.0
        got = self.cls._compute_loss_chunked(fake, self.student, self.batch())
        want = self.cls._compute_loss_chunked(self.fake_self("vanilla"), self.student, self.batch())
        self.assertAlmostEqual(got.item(), want.item(), places=4)  # bf16 target storage vs bf16 teacher logits

    def test_interp_needs_no_ref_prompt(self):
        batch = self.batch()
        del batch["ref_prompt_ids"], batch["ref_prompt_mask"]
        self.cls._compute_loss_chunked(self.fake_self("interp"), self.student, batch)


@unittest.skipUnless(HAS_STACK, "needs trl/transformers/datasets")
class InterpConfigTests(unittest.TestCase):
    def test_config_accepts_and_rejects(self):
        from opsd.config import DistilConfig

        with tempfile.TemporaryDirectory() as d:
            base = dict(output_dir=d, report_to="none", use_vllm=False, bf16=False, sync_ref_model=False,
                        per_device_train_batch_size=1, gradient_accumulation_steps=1)
            cfg = DistilConfig(**base, research_target="interp", chunked_loss=True, interp_lambda=0.64)
            self.assertEqual(cfg.interp_lambda, 0.64)
            for extra in (dict(chunked_loss=False), dict(chunked_loss=True, research_mask="fork"),
                          dict(chunked_loss=True, interp_lambda=0.0)):
                with self.assertRaises(ValueError):
                    DistilConfig(**{**base, **extra}, research_target="interp")

    def test_train_cli_passes_lambda(self):
        import train

        src = open(train.__file__).read()
        self.assertIn('"interp_lambda": args.interp_lambda', src)
        import re
        m = re.search(r'"--research_target", choices=\[([^\]]*)\]', src)
        self.assertIsNotNone(m)
        self.assertIn('"interp"', m.group(1))


if __name__ == "__main__":
    unittest.main()
