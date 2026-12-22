"""距離・速度の取り出しと、学習時の合成が変わらないことを確認する。"""
import unittest

import numpy as np

from diag_key_motion import Stroke, align_centers, angle, sites
from encoder import POS
from feats import featurize
from summarize_key_motion import bootstrap
from synth_adjacent import render
from timing_adjacent import passage, retime


class MotionTest(unittest.TestCase):
    def test_only_straight_ha_ga(self):
        for keys in ("iha", "nga", "oha", "uga", "nha"):
            self.assertTrue(passage(keys, 1))
        for keys in ("aha", "aga", "ihe", "iia", "uha", "hha"):
            self.assertFalse(passage(keys, 1))
        self.assertFalse(passage("ha", 0))
        self.assertFalse(passage("ih", 1))

    def test_same_line_new_clock(self):
        from unittest.mock import Mock
        # 前の i が連続する場合でも、中央の h または g の時刻だけを使う。
        x = np.linspace(7., .5, 20)
        original = np.column_stack([x, np.ones_like(x), np.arange(len(x)) / 60])
        for key, sign in (("h", 1), ("g", -1)):
            rng = Mock()
            rng.normal.return_value = .27
            rng.lognormal.return_value = .082
            via = (7. - POS[key][0]) / 6.5 * original[-1, 2]
            new = retime(original, "ii"+key+"a", 2, [0., via, original[-1, 2]], rng)
            np.testing.assert_array_equal(new[np.isin(new[:, 0], x), :2], original[:, :2])
            self.assertTrue(np.all(np.diff(new[:, 2]) > 0))
            np.testing.assert_allclose(featurize(original, True), featurize(new, True), atol=1e-5)
            m = Stroke(new, "i"+key+"a").measure(1, "g" if key == "h" else "h")
            self.assertAlmostEqual(sign*m["slow_neighbor"], .27, delta=.06)
            self.assertAlmostEqual(m["slow_ms"], 82., delta=2.)
            self.assertLess(m["gap_ms"], 50.)
        self.assertIs(retime(original, "aha", 1, [], None), original)

    def test_same_key_revisited(self):
        x = np.r_[np.arange(.5, 5.5, .05), np.arange(5.5, .45, -.05)]
        path = np.column_stack([x, np.ones_like(x)])
        self.assertEqual(align_centers(path, "aha"), [0, 100, 200])
        self.assertEqual(angle(np.array([1., 0.]), np.array([-1., 0.])), 180.)

    def test_turn_sign(self):
        for d in (-.25, .5):
            x = np.linspace(.5, POS["h"][0] + d, 160)
            x = np.r_[x, x[::-1]]
            path = np.column_stack([x, np.ones_like(x), np.arange(len(x)) / 60])
            m = Stroke(path, "aha").measure(1, "g")
            self.assertAlmostEqual(m["turn_out"], d, places=3)
            self.assertAlmostEqual(m["entry"], 0., places=3)

    def test_slow_near_neighbor(self):
        # l → h → a、g の中心で 100 ms 余分に滞在する。
        x = np.linspace(8.5, .5, 161)
        t = np.arange(len(x)) * .005 + .10 * (x < 4.5)
        path = np.column_stack([x, np.ones_like(x), t])
        m = Stroke(path, "lha").measure(1, "g")
        self.assertNotIn("turn_out", m)
        self.assertAlmostEqual(m["slow_ms"], 125.)
        self.assertAlmostEqual(m["slow_neighbor"], 1., delta=.06)
        self.assertEqual(m["slow_rival"], 1.)
        with self.assertRaises(ValueError):
            Stroke(path[::-1], "lha")

    def test_sites(self):
        self.assertIn((3, 2, "hg", "g"), list(sites("aiiha")))
        self.assertFalse(any(s[2] == "hg" for s in sites("aiihha")))

    def test_raw_matches_training(self):
        count = 0
        for seed in range(12):
            normal = render("koreha", 4, "g", np.random.default_rng(seed))
            raw = render("koreha", 4, "g", np.random.default_rng(seed), raw=True)
            if normal is None:
                self.assertIsNone(raw)
                continue
            count += 1
            for i in (0, 1):
                np.testing.assert_array_equal(normal[i], featurize(raw[i]))
        self.assertGreater(count, 0)

    def test_bootstrap_preserves_blocks(self):
        values = np.array([10, 1, 7, 2, 15.])
        ids = np.array([0, 1, 1, 1, 2])
        draws = np.array([[1, 1, 1], [0, 1, 2], [2, 1, 0], [1, 0, 1]])
        for rate, stat in [(False, np.median), (True, np.mean)]:
            expected = [stat(np.repeat(values, n[ids])) for n in draws]
            np.testing.assert_allclose(bootstrap(values, ids, draws, rate), expected)


if __name__ == "__main__":
    unittest.main()
