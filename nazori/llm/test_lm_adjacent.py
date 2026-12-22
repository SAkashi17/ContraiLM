"""実データや重みを読み込まずに対照位置・勾配・平均を検査する。"""
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from export_lm_adjacent import combine
from lm_adjacent_data import Target, contrast_token
from swipe_llm import SEP_OUT
from train_lm_adjacent import (deterministic_logits, locations, objective, protected_positions,
                              teacher_kl)


class Characters:
    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=list(map(ord, text)))

    def decode(self, ids):
        return "".join(map(chr, ids))


class ContrastTokenTest(unittest.TestCase):
    def test_both_directions(self):
        tok = Characters()
        for gold, other, direction in [("ハ", "ガ", "hg"), ("ガ", "ハ", "gh")]:
            text = "キミ" + gold + "スキ"
            ids = tok(text + SEP_OUT + "表記").input_ids
            tag = contrast_token(tok, ids, text, "キミ" + other + "スキ", direction, "hepburn")
            self.assertEqual(tag, Target(2, ord(gold), ord(other), direction))

    def test_reject_multiple_or_mismatched_keys(self):
        tok = Characters()
        ids = tok("ハナ" + SEP_OUT).input_ids
        for alt, direction in [("ガニ", "hg"), ("ガナ", "gh"), ("カナ", "hk"),
                               ("ハナ", "hg"), ("ガ", "hg"), ("ギナ", "hg")]:
            with self.subTest(alt=alt, direction=direction):
                self.assertIsNone(contrast_token(tok, ids, "ハナ", alt, direction, "hepburn"))
        self.assertIsNone(contrast_token(tok, ids[1:], "ハナ", "ガナ", "hg", "hepburn"))

    def test_reject_token_spanning_two_kana(self):
        class Merged(Characters):
            def __call__(self, text, add_special_tokens=False):
                return super().__call__(text.replace("ハナ", "花").replace("ガナ", "仮"))

            def decode(self, ids):
                return super().decode(ids).replace("花", "ハナ").replace("仮", "ガナ")

        tok = Merged()
        ids = tok("ハナ" + SEP_OUT).input_ids
        self.assertIsNone(contrast_token(tok, ids, "ハナ", "ガナ", "hg", "hepburn"))


class LossTest(unittest.TestCase):
    def test_only_target_pairs_receive_extra_gradient(self):
        labels = torch.tensor([[-100, -100, 4, 2, 5], [-100, 3, 1, -100, -100],
                               [-100, -100, -100, 2, 3]])
        tags = [Target(1, 2, 3, "hg"), Target(0, 3, 2, "gh"), None]
        coords = locations(labels, tags)
        self.assertEqual(coords.T.tolist(), [[0, 2, 2, 3], [1, 0, 3, 2]])
        logits = torch.zeros((3, 5, 6), requires_grad=True)
        ce, _ = objective(logits, labels, coords, 0.)
        ref = F.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:])
        torch.testing.assert_close(ce, ref)
        loss, _ = objective(logits, labels, coords, .15)
        delta, = torch.autograd.grad(loss - ce, logits)
        expected = torch.zeros_like(logits)
        expected[0, 2, 2] = expected[1, 0, 3] = -.15 / 4
        expected[0, 2, 3] = expected[1, 0, 2] = .15 / 4
        torch.testing.assert_close(delta, expected)

    def test_reject_invalid_locations(self):
        for tag in (None, Target(0, 2, 2, "hg"), Target(0, 3, 2, "gh")):
            with self.assertRaises(ValueError):
                locations(torch.tensor([[-100, 2]]), [tag])

    def test_average_lora_updates(self):
        a, b = "proj.lora_A.default.weight", "proj.lora_B.default.weight"
        rng = torch.Generator().manual_seed(5)
        states = [{a: torch.randn(2, 4, generator=rng), b: torch.randn(3, 2, generator=rng)}
                  for _ in range(3)]
        merged = combine(states)
        expected = torch.stack([s[b] @ s[a] for s in states]).mean(0)
        torch.testing.assert_close(merged[b] @ merged[a], expected)
        with self.assertRaises(ValueError):
            combine([states[0], {a: states[0][a]}])


class TeacherKLTest(unittest.TestCase):
    def test_kl_direction_mask_and_gradients(self):
        labels = torch.tensor([[-100, -100, 2, 1, 0], [-100, 0, 1, -100, -100]])
        coords = locations(labels, [Target(1, 1, 2, "hg"), None])
        valid = protected_positions(labels, coords)
        self.assertEqual(valid.tolist(), [[False, True, False, True], [True, True, False, False]])
        rng = torch.Generator().manual_seed(21)
        teacher = torch.randn((2, 5, 3), generator=rng, requires_grad=True)
        student = torch.randn((2, 5, 3), generator=rng, requires_grad=True)
        loss = teacher_kl(student, teacher, valid)
        p = teacher.detach()[:, :-1][valid].softmax(-1)
        q = student.detach()[:, :-1][valid].log_softmax(-1)
        torch.testing.assert_close(loss, F.kl_div(q, p, reduction="batchmean"))
        loss.backward()
        self.assertIsNone(teacher.grad)
        expected = torch.zeros_like(student)
        expected[:, :-1][valid] = (q.exp() - p) / valid.sum()
        torch.testing.assert_close(student.grad, expected)

    def test_matching_teacher_and_empty_mask(self):
        scores = torch.randn(1, 3, 5, requires_grad=True)
        loss = teacher_kl(scores, scores.detach(), torch.tensor([[False, True]]))
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(scores.grad, torch.zeros_like(scores))
        labels = torch.tensor([[-100, 1]])
        with self.assertRaises(ValueError):
            protected_positions(labels, locations(labels, [Target(0, 1, 2, "hg")]))

    def test_kl_pass_disables_dropout_and_restores_training(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.drop = torch.nn.Dropout(p=1.)

            def forward(self, inputs_embeds, attention_mask, use_cache):
                return SimpleNamespace(logits=self.drop(inputs_embeds))

        model = Model()
        x = torch.ones(1, 3, 4, requires_grad=True)
        result = deterministic_logits(model, x, None)
        self.assertTrue(model.training and model.drop.training)
        torch.testing.assert_close(result, x)
        result.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))


if __name__ == "__main__":
    unittest.main()
