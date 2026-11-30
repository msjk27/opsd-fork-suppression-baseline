"""CPU tests for the Purified OPSD PMI target (research/pmi.py and its trainer hook).

The formula tests need only torch. The trainer/dataset tests need the training stack (trl, transformers, datasets)
and are skipped in the torch-only CI.
"""
import importlib.util
import inspect
import tempfile
import unittest
from collections import defaultdict
from types import MethodType, SimpleNamespace

import torch
from torch.nn.functional import log_softmax

from research.pmi import default_ref_template, pmi_target_inplace

HAS_STACK = all(importlib.util.find_spec(m) for m in ("trl", "transformers", "datasets"))
TEAM_TEMPLATE = ("{prompt}\n\nThis is an example for a response to the question:\n{gold_answer}\n\n"
                 "Now answer with a response of your own, including the thinking process.")


def literal_pmi(t, r, b, tau=1.0, beta=1.0, clip=10.0, center=True):
    """Paper Eq. (13)-(16) in float64, no chunking."""
    d = log_softmax(t.double() / tau, -1) - log_softmax(r.double() / tau, -1)
    if center:
        d = d - d.mean(-1, keepdim=True)
    if clip:
        d = clip * torch.tanh(d / clip)
    return log_softmax(log_softmax(b.double() / tau, -1) + d / beta, -1)


def literal_jsd(s_logps, t_logps, alpha):
    """Upstream DistilTrainer generalized JSD per token (alpha=0.5 in the team recipe), float64."""
    a = torch.tensor(alpha, dtype=torch.float64)
    mix = torch.logsumexp(torch.stack([s_logps + torch.log(1 - a), t_logps + torch.log(a)]), 0)
    kl_t = (t_logps.exp() * (t_logps - mix)).sum(-1)
    kl_s = (s_logps.exp() * (s_logps - mix)).sum(-1)
    return a * kl_t + (1 - a) * kl_s


def rand(B=2, C=9, V=41, scale=3.0):
    return torch.randn(B, C, V) * scale


class PMIFormulaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_default_ref_template_drops_only_the_problem(self):
        ref = default_ref_template(TEAM_TEMPLATE)
        self.assertEqual(ref, TEAM_TEMPLATE[len("{prompt}\n\n"):])
        self.assertNotIn("{prompt}", ref)
        self.assertIn("{gold_answer}", ref)
        for bad in ("Problem: {prompt}\n\n{gold_answer}", "{prompt}\n{gold_answer}", "{prompt}\n\n{gold_answer} {prompt}"):
            with self.assertRaises(ValueError):
                default_ref_template(bad)

    def test_matches_literal_formula(self):
        for tau, beta, clip, center, chunk in [(1.0, 1.0, 10.0, True, 4), (1.0, 2.0, 1.0, True, 1),
                                               (0.7, 0.5, None, False, 1000), (1.3, 1.0, 0.5, True, 3)]:
            t, r, b = rand(scale=8.0), rand(scale=8.0), rand()
            mask = torch.ones(2, 9, dtype=torch.bool)
            got, _ = pmi_target_inplace(t.clone(), r, b, mask, tau, beta, clip, center, chunk)
            self.assertTrue(torch.allclose(got.double(), literal_pmi(t, r, b, tau, beta, clip, center), atol=1e-5))

    def test_writes_into_teacher_buffer(self):
        t, r, b = rand().bfloat16(), rand().bfloat16(), rand().bfloat16()
        buf = t.clone()
        got, _ = pmi_target_inplace(buf, r, b, torch.ones(2, 9, dtype=torch.bool), chunk=4)
        self.assertEqual(got.data_ptr(), buf.data_ptr())
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(got.double(), literal_pmi(t, r, b), atol=0.1))  # bf16 rounding only

    def test_zero_residual_gives_base(self):
        t, b = rand(), rand()
        got, stats = pmi_target_inplace(t.clone(), t.clone(), b, torch.ones(2, 9, dtype=torch.bool))
        self.assertTrue(torch.allclose(got, log_softmax(b, -1), atol=1e-5))
        self.assertLess(abs(stats["kl_target_base"].item()), 1e-6)
        self.assertEqual(stats["top1_target_eq_base"].item(), 1.0)
        self.assertEqual(stats["clip_frac"].item(), 0.0)

    def test_centering_irrelevant_without_clip(self):
        t, r, b = rand(), rand(), rand()
        m = torch.ones(2, 9, dtype=torch.bool)
        a, _ = pmi_target_inplace(t.clone(), r, b, m, clip=None, center=True)
        c, _ = pmi_target_inplace(t.clone(), r, b, m, clip=None, center=False)
        self.assertTrue(torch.allclose(a, c, atol=1e-5))
        self.assertTrue(torch.allclose(a.exp().sum(-1), torch.ones(2, 9), atol=1e-5))

    def test_clip_bounds_correction(self):
        t, r, b = rand(scale=50.0), rand(scale=50.0), rand()
        got, stats = pmi_target_inplace(t.clone(), r, b, torch.ones(2, 9, dtype=torch.bool), clip=1.0)
        corr = got - log_softmax(b, -1)
        self.assertTrue(((corr.max(-1).values - corr.min(-1).values) <= 2.0 + 1e-4).all())
        self.assertGreater(stats["clip_frac"].item(), 0.5)

    def test_stats_use_mask_only(self):
        t, r, b = rand(), rand(), rand()
        mask = torch.zeros(2, 9, dtype=torch.bool)
        mask[0, :3] = True
        _, s1 = pmi_target_inplace(t.clone(), r, b, mask)
        t2 = t.clone()
        t2[:, 3:] = torch.randn_like(t2[:, 3:]) * 30  # change only unmasked positions
        t2[1] = torch.randn_like(t2[1]) * 30
        _, s2 = pmi_target_inplace(t2, r, b, mask)
        for k in s1:
            self.assertAlmostEqual(s1[k].item(), s2[k].item(), places=5)


def tiny_qwen3(seed):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=256, tie_word_embeddings=True)
    torch.manual_seed(seed)
    m = Qwen3ForCausalLM(cfg)
    m.config._attn_implementation = "eager"
    return m


@unittest.skipUnless(HAS_STACK, "needs trl/transformers/datasets")
class PMITrainerHookTests(unittest.TestCase):
    """Run DistilTrainer._compute_loss_chunked on a tiny Qwen3 with a stand-in `self` (no FSDP, no vLLM)."""

    def setUp(self):
        from opsd.trainer import DistilTrainer

        torch.manual_seed(5)
        self.student = tiny_qwen3(1).train()
        self.frozen = tiny_qwen3(2).eval()  # different weights, so student != teacher and gradients are non-zero
        self.cls = DistilTrainer
        # Variable prompt lengths (left padded) and completion lengths (right padded), as the trainer produces them.
        self.examples = []
        for p_len, t_len, r_len, c_len in [(5, 14, 10, 9), (3, 11, 6, 6)]:
            self.examples.append({k: torch.randint(1, 97, (n,)) for k, n in
                                  [("prompt", p_len), ("teacher", t_len), ("ref", r_len), ("comp", c_len)]})

    def batch(self, ref_key="ref"):
        def left(key):
            n = max(len(e[key]) for e in self.examples)
            ids = torch.stack([torch.cat([torch.zeros(n - len(e[key]), dtype=torch.long), e[key]]) for e in self.examples])
            mask = torch.stack([torch.cat([torch.zeros(n - len(e[key]), dtype=torch.long),
                                           torch.ones(len(e[key]), dtype=torch.long)]) for e in self.examples])
            return ids, mask
        c = max(len(e["comp"]) for e in self.examples)
        comp = torch.stack([torch.cat([e["comp"], torch.zeros(c - len(e["comp"]), dtype=torch.long)]) for e in self.examples])
        cmask = torch.stack([torch.cat([torch.ones(len(e["comp"]), dtype=torch.long),
                                        torch.zeros(c - len(e["comp"]), dtype=torch.long)]) for e in self.examples])
        (p, pm), (t, tm), (r, rm) = left("prompt"), left("teacher"), left(ref_key)
        return {"prompt_ids": p, "prompt_mask": pm, "teacher_prompt_ids": t, "teacher_prompt_mask": tm,
                "ref_prompt_ids": r, "ref_prompt_mask": rm, "completion_ids": comp, "completion_mask": cmask}

    def fake_self(self, target):
        args = SimpleNamespace(research_mask="vanilla", research_diagnostics=False, research_target=target,
                               pmi_beta=1.0, pmi_clip=10.0, pmi_center=True, chunked_loss_size=4)
        fake = SimpleNamespace(
            args=args, top_entropy_quantile=1.0, beta=0.0, num_loss_tokens_to_skip=3, teacher_temperature=None,
            temperature=1.0, alpha=0.5, ref_model=self.frozen, model=self.student, use_vllm=False,
            vllm_importance_sampling_correction=False, generate_from_teacher=False,
            current_gradient_accumulation_steps=1, accelerator=SimpleNamespace(gather=lambda x: x.reshape(1)),
            _metrics=defaultdict(lambda: defaultdict(list)),
            model_kwarg_keys=inspect.signature(self.student.forward).parameters.keys())
        fake._completion_logits = MethodType(self.cls._completion_logits, fake)
        fake._pmi_target_logits = MethodType(self.cls._pmi_target_logits, fake)
        return fake

    def literal_loss(self, target):
        """Per-example, unpadded forwards and the literal formulas; mean over loss tokens, then over the batch."""
        losses = []
        for e in self.examples:
            n = len(e["comp"])

            def logps(model, prompt):
                with torch.set_grad_enabled(model is self.student):
                    out = model(input_ids=torch.cat([prompt, e["comp"]])[None]).logits[0, len(prompt) - 1:-1]
                return out.double()
            s = log_softmax(logps(self.student, e["prompt"]), -1)
            if target == "vanilla":
                t = log_softmax(logps(self.frozen, e["teacher"]), -1)
            else:
                t = literal_pmi(logps(self.frozen, e["teacher"]), logps(self.frozen, e["ref"]),
                                logps(self.frozen, e["prompt"]))
            per_tok = literal_jsd(s, t, 0.5)
            keep = torch.arange(n) >= 3
            losses.append(per_tok[keep].mean())
        return torch.stack(losses).mean()

    def test_vanilla_path_unchanged(self):
        got = self.cls._compute_loss_chunked(self.fake_self("vanilla"), self.student, self.batch())
        want = self.literal_loss("vanilla")
        self.assertAlmostEqual(got.item(), want.item(), places=5)

    def test_pmi_loss_and_gradient_match_literal(self):
        fake = self.fake_self("pmi")
        got = self.cls._compute_loss_chunked(fake, self.student, self.batch())
        g_got = torch.autograd.grad(got, list(self.student.parameters()))
        want = self.literal_loss("pmi")
        g_want = torch.autograd.grad(want, list(self.student.parameters()))
        self.assertAlmostEqual(got.item(), want.item(), places=5)
        for a, b in zip(g_got, g_want):
            self.assertTrue(torch.allclose(a.double(), b.double(), atol=1e-6))
        self.assertTrue(all(p.grad is None for p in self.frozen.parameters()))
        for k in ("kl_target_base", "kl_teacher_base", "kl_target_teacher", "clip_frac",
                  "top1_target_eq_teacher", "top1_target_eq_base"):
            self.assertEqual(len(fake._metrics["train"][f"pmi/{k}"]), 1)

    def test_pmi_with_ref_equal_teacher_trains_toward_base(self):
        """Delta = 0 when the probe equals the teacher prompt, so the target must be the frozen base on the student prompt."""
        for e in self.examples:
            e["ref"] = e["teacher"]
        got = self.cls._compute_loss_chunked(self.fake_self("pmi"), self.student, self.batch())
        losses = []
        for e in self.examples:
            ids = torch.cat([e["prompt"], e["comp"]])[None]
            lo = len(e["prompt"]) - 1
            s = log_softmax(self.student(input_ids=ids).logits[0, lo:-1].double(), -1)
            with torch.no_grad():
                b = log_softmax(self.frozen(input_ids=ids).logits[0, lo:-1].double(), -1)
            losses.append(literal_jsd(s, b, 0.5)[3:].mean())
        self.assertAlmostEqual(got.item(), torch.stack(losses).mean().item(), places=5)


@unittest.skipUnless(HAS_STACK, "needs trl/transformers/datasets")
class PMIConfigAndDataTests(unittest.TestCase):
    def test_dataset_ref_prompt(self):
        from datasets import Dataset
        from train import prepare_distil_dataset

        raw = Dataset.from_list([{"problem": "Find x if 2x+3=7.", "solution": "x = 2, so \\boxed{2}."},
                                 {"problem": "Cost is $5.", "solution": "Answer \\boxed{5}"}])
        van = prepare_distil_dataset(raw, "problem", "solution", TEAM_TEMPLATE)
        self.assertNotIn("ref_prompt", van.column_names)
        pmi = prepare_distil_dataset(raw, "problem", "solution", TEAM_TEMPLATE,
                                     ref_prompt_template=default_ref_template(TEAM_TEMPLATE))
        self.assertEqual([r["teacher_prompt"] for r in pmi], [r["teacher_prompt"] for r in van])
        for row in pmi:
            problem = row["prompt"][0]["content"]
            teacher = row["teacher_prompt"][0]["content"]
            ref = row["ref_prompt"][0]["content"]
            self.assertEqual(teacher, f"{problem}\n\n{ref}")
            self.assertNotIn(problem, ref)

    def test_config_rejects_unwired_combinations(self):
        from opsd.config import DistilConfig

        with tempfile.TemporaryDirectory() as d:
            base = dict(output_dir=d, report_to="none", use_vllm=False, bf16=False, sync_ref_model=False,
                        per_device_train_batch_size=1, gradient_accumulation_steps=1)
            DistilConfig(**base, research_target="pmi", chunked_loss=True)
            for extra in (dict(chunked_loss=False), dict(chunked_loss=True, research_mask="fork"),
                          dict(chunked_loss=True, sync_ref_model=True), dict(chunked_loss=True, pmi_beta=0.0)):
                with self.assertRaises(ValueError):
                    DistilConfig(**{**base, **extra}, research_target="pmi")
            with self.assertRaises(ValueError):
                DistilConfig(**base, research_target="other")


if __name__ == "__main__":
    unittest.main()
