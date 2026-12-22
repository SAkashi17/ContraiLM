"""データや学習済みモデルを使わない隣接キー対照学習のテスト。"""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from encoder import POS
from eval_adjacent import model_dirs, verify_control
from feats import FEAT_DIM, N_CLASSES, SYM2ID, encode_raw
from replay_adjacent import replace_encoder
from synth2 import random_style, runs, synth_stroke
from synth_adjacent import FocusedSamples, SCHEDULE, aim_for, pair_pool
from timing_adjacent import TimingMix
from train_adjacent import NEIGHBORS, fits, hardest, make_batches, objective, substitutions


class ContrastTest(unittest.TestCase):
    def test_neighbors(self):
        for a, keys in NEIGHBORS.items():
            self.assertNotIn(a, keys)
            for b in keys:
                self.assertIn(a, NEIGHBORS[b])
        self.assertIn("g", NEIGHBORS["h"])
        self.assertIn("k", NEIGHBORS["m"])
        self.assertNotIn("o", NEIGHBORS["u"])
        self.assertFalse(NEIGHBORS["-"])

    def test_allowed_and_impossible(self):
        candidates = dict(substitutions("io", {"io", "uo"}, 2))
        self.assertNotIn("uo", candidates)
        self.assertNotIn("oo", candidates)
        self.assertIn("oo", dict(substitutions("io", {"io"}, 3)))
        self.assertTrue(all(sum(a != b for a, b in zip(x, "io")) == 1 for x in candidates))

    def test_hardest_and_gradient(self):
        # 1 コマなら正解 h と誤り g の logit 差だけで損失を検算できる。
        x = torch.zeros(2, 1, N_CLASSES)
        x[0, 0, SYM2ID["g"]] = 2
        x[0, 0, SYM2ID["p"]] = 3  # 非隣接
        x.requires_grad_()
        lp = x.log_softmax(-1)
        lens = torch.ones(2, dtype=torch.long)
        y = torch.tensor(encode_raw("ha"))
        jp = [("h", {"h"})]
        self.assertEqual(hardest(lp, lens, jp), ([0], [encode_raw("g")], ["h→g"]))
        loss, _, extra, _ = objective(lp, lens, y, lens, jp, 1.)
        self.assertAlmostEqual(extra, F.softplus(torch.tensor(2.)).item() / 2)
        control = F.ctc_loss(lp.transpose(0, 1), y, lens, lens)
        torch.testing.assert_close(control, objective(lp, lens, y, lens, jp, 0.)[0])
        (loss - control).backward()
        self.assertLess(x.grad[0, 0, SYM2ID["h"]], 0.)
        self.assertGreater(x.grad[0, 0, SYM2ID["g"]], 0.)
        torch.testing.assert_close(x.grad[1], torch.zeros_like(x.grad[1]))
        self.assertEqual(objective(lp, lens, torch.tensor(encode_raw("-a")), lens, [("-", {"-"})], 1.)[2], 0.)

    def test_variable_lengths(self):
        torch.manual_seed(41)
        lp = torch.randn(3, 9, N_CLASSES).log_softmax(-1)
        lens = torch.tensor([4, 2, 8])
        jp = [("nga", {"nga"}), ("-", {"-"}), ("kitte", {"kitte"})]
        idx, ys, _ = hardest(lp, lens, jp)
        self.assertEqual(idx, [0, 2])
        for i, y in zip(idx, ys):
            keys, allowed = jp[i]
            def cost(s):
                return F.ctc_loss(lp[:, :lens[i]][i:i+1].transpose(0, 1), torch.tensor(s),
                                  lens[i:i+1], torch.tensor([len(s)]), reduction="sum").item()
            self.assertEqual(cost(y), min(cost(encode_raw(s)) for s, _ in substitutions(keys, allowed, lens[i])))


    def test_batch_boundaries(self):
        # 256 件ずつ分割して採点する境界をまたぐ。
        n = 100
        lp = torch.randn(n, 1, N_CLASSES).log_softmax(-1)
        ids, ys, _ = hardest(lp, torch.ones(n, dtype=torch.long), [("h", {"h"})] * n)
        self.assertEqual(ids, list(range(n)))
        choices = encode_raw(NEIGHBORS["h"])
        for i, y in enumerate(ys):
            self.assertEqual(y, [max(choices, key=lambda j: lp[i, 0, j])])

    def test_export_changes_only_encoder(self):
        h = json.dumps({"tensors": {"enc.a": [0, [1]], "sep": [1, [1]]}}).encode()
        base = struct.pack("<I", len(h)) + h + struct.pack("<ff", 1., 2.)
        result = replace_encoder(base, {"a": torch.tensor([3.])})
        self.assertEqual(result, base[:-8] + struct.pack("<ff", 3., 2.))
        with self.assertRaises(ValueError):
            replace_encoder(base, {"a": torch.tensor([float("nan")])})


class FocusedTest(unittest.TestCase):
    def setUp(self):
        words = ("aiha", "aiga", "siro", "soro", "tuka", "tika", "kana", "kama", "tama", "taka")
        chunks = [dict(hepburn=k, kunrei=k, reading=k) for k in words]
        self.pool = pair_pool(SimpleNamespace(sents=[dict(chunks=chunks)], words=[]))

    def test_landmarks_do_not_change_normal_stroke(self):
        for keys in ("a", "kitte", "konnnichiha"):
            times = []
            rng = np.random.default_rng(1)
            style = random_style(rng)
            x = synth_stroke(keys, POS, np.random.default_rng(2), **style)
            y = synth_stroke(keys, POS, np.random.default_rng(2), key_times=times, **style)
            np.testing.assert_array_equal(x, y)
            self.assertEqual(len(times), len(runs(keys)[0]))
            self.assertTrue(np.all(np.diff(times) > 0))
            self.assertLessEqual(times[-1], y[-1, 2])

    def test_geometry(self):
        rng = np.random.default_rng(12)
        self.assertEqual(aim_for("iha", 1, "g", rng)[0], "pass")
        self.assertEqual(aim_for("aga", 1, "h", rng)[0], "overshoot")
        self.assertEqual(aim_for("uju", 1, "k", rng)[0], "boundary")

    def test_pairs(self):
        generator = FocusedSamples(self.pool, 41)
        batch = generator.batch(fits, lambda k: {k})
        self.assertEqual(len(batch), 12)
        for pair, left, right in zip(SCHEDULE, batch[::2], batch[1::2], strict=True):
            self.assertEqual([a+b for a, b in zip(left[0], right[0]) if a != b], [pair])
            self.assertIn(pair[1], NEIGHBORS[pair[0]])
            for keys, allowed, normal, targeted in (left, right):
                self.assertIn(keys, allowed)
                self.assertFalse(np.array_equal(normal, targeted))
                for f in (normal, targeted):
                    self.assertTrue(np.isfinite(f).all())
                    self.assertTrue(fits(keys, (len(f) + 1) // 2))
        self.assertEqual(sum(generator.stats[m] for m in ("pass", "boundary", "overshoot")), 12)

    def test_matching_batches(self):
        # ここではダミーの読みがローマ字そのものなので、許す綴りも同じ 1 通り。
        old = [(np.ones((8, FEAT_DIM)), [1]) for _ in range(64)]
        with patch("train_adjacent.sample_examples", return_value=(old, [("a", {"a"})] * 40)), \
             patch("train_adjacent.accepted_spellings", side_effect=lambda k: {k}):
            batches, jp = make_batches(None, None, None, None, FocusedSamples(self.pool, 43))
        a, b = batches["matched"], batches["targeted"]
        self.assertEqual(a[0].shape, b[0].shape)
        for k in (2, 3):
            torch.testing.assert_close(a[k], b[k])
        changed = (a[0] != b[0]).flatten(1).any(1).nonzero().flatten().tolist()
        self.assertEqual(changed, list(range(28, 40)))
        self.assertEqual(len(jp), 40)

    def test_timing_keeps_draws(self):
        old = FocusedSamples(self.pool, 41)
        new = FocusedSamples(self.pool, 41, timing=True)
        for _ in range(3):
            a = old.batch(fits, lambda k: {k})
            b = new.batch(fits, lambda k: {k})
            for i, (left, right) in enumerate(zip(a, b, strict=True)):
                self.assertEqual(left[:2], right[:2])
                for j in (2, 3):
                    np.testing.assert_array_equal(left[j], right[j])
                self.assertEqual(np.array_equal(right[3], right[4]), i >= 4)
        self.assertEqual(new.stats["eligible"], 12)
        self.assertEqual(new.rng.bit_generator.state, old.rng.bit_generator.state)

    def test_mixing_strata(self):
        mix = TimingMix(41)
        for _ in range(10):
            both = mix.use_new(("iha", "iga"), 1)
            single = mix.use_new(("uha", "uga"), 1)
            self.assertFalse(mix.use_new(("aha", "aga"), 1))
            self.assertNotEqual(single, mix.use_new(("uha", "uga"), 1))
            self.assertNotEqual(both, mix.use_new(("oha", "oga"), 1))
            self.assertFalse(mix.pending)

    def test_mix_reference(self):
        with TemporaryDirectory() as directory:
            prior = Path(directory)
            run = prior / "mixed"
            run.mkdir()
            dirs = model_dirs(run, prior / "paired", timing=True, mix_from=prior)
            self.assertEqual(dirs["targeted_mean"], prior)
            self.assertEqual(dirs["timed_mean"], prior)
            self.assertEqual(dirs["mixed_mean"], run)
            with self.assertRaises(ValueError):
                verify_control(run, prior)
            ck = {"model": {"p": torch.ones(2)}}
            for d in (prior, run):
                torch.save(ck, d / "targeted_mean.pt")
            self.assertEqual(verify_control(run, prior), ["targeted_mean.pt"])
            ck["model"]["p"][0] = 0
            torch.save(ck, run / "targeted_mean.pt")
            with self.assertRaises(ValueError):
                verify_control(run, prior)

    def test_mixed_training_batch(self):
        old = FocusedSamples(self.pool, 43, timing=True)
        new = FocusedSamples(self.pool, 43, timing=True, mix=True)

        def fake_batch(*args):
            return [(np.ones((8, FEAT_DIM)), [1]) for _ in range(64)], [("a", {"a"})] * 40

        with patch("train_adjacent.sample_examples", side_effect=fake_batch), \
             patch("train_adjacent.accepted_spellings", side_effect=lambda k: {k}):
            for _ in range(3):
                prev, jp = make_batches(None, None, None, None, old)
                now, jp2 = make_batches(None, None, None, None, new)
                self.assertEqual(jp, jp2)
                torch.testing.assert_close(prev["targeted"], now["targeted"], rtol=0, atol=0)
                x, lengths, y, sizes = now["mixed"]
                chosen = (x != prev["targeted"][0]).flatten(1).any(1)
                indices = chosen.nonzero().flatten().tolist()
                self.assertIn(indices, ([28, 29], [30, 31]))
                for src, mask in (("timed", chosen), ("targeted", ~chosen)):
                    a, b, c, d = prev[src]
                    torch.testing.assert_close((x[mask], lengths[mask], y, sizes), (a[mask], b[mask], c, d))
        self.assertEqual(old.clock.bit_generator.state, new.clock.bit_generator.state)
        self.assertEqual(old.rng.bit_generator.state, new.rng.bit_generator.state)
        for k in ("h", "g"):
            self.assertEqual(new.stats["mix_new_" + k], 3)
            self.assertEqual(new.stats["mix_old_" + k], 3)


if __name__ == "__main__":
    unittest.main()
