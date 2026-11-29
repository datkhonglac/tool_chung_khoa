"""Kiểm tra tín hiệu cuối phiên, dữ liệu khởi tạo và thống kê sau tín hiệu."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from vnsa.data.providers import CSVProvider
from vnsa.report.technical import method_lines
from vnsa.ta.indicators import add_indicators
from vnsa.ta.methods import EVENTS, crossed_up, event_study, method_series
from vnsa.ta.structure import structure_lines


class TechnicalMethodsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / "data/sample/prices"
        cls.ind = add_indicators(CSVProvider(folder).ohlcv("DEMO_A"))

    def test_prefix_invariance_and_warmup(self):
        full = method_series(self.ind)
        for end in (12, 200, 252, 253, 388):
            pd.testing.assert_frame_equal(method_series(self.ind.iloc[:end]), full.iloc[:end])
        self.assertTrue(full.momentum.iloc[:252].isna().all())
        self.assertAlmostEqual(full.momentum.iloc[252], self.ind.close[252] / self.ind.close[0] - 1)
        self.assertTrue(full.distance.iloc[:251].isna().all())
        self.assertAlmostEqual(full.distance[251], 1 - self.ind.close[251] / self.ind.high[:252].max())

    def test_flow_formula_and_zero_volume(self):
        d = self.ind.iloc[:60].copy()
        m = method_series(d)
        signed_vol = (2*d.close - d.high - d.low).div((d.high - d.low).replace(0, np.nan)).fillna(0) * d.volume
        self.assertAlmostEqual(m.cmf.iloc[-1], signed_vol.tail(20).sum() / d.volume.tail(20).sum())
        ad = signed_vol.cumsum()
        expected = ad.ewm(span=3, adjust=False).mean() - ad.ewm(span=10, adjust=False).mean()
        self.assertAlmostEqual(m.chaikin.iloc[-1], expected.iloc[-1])
        m = method_series(d.assign(volume=0, high=d.close, low=d.close))
        self.assertTrue(m.cmf.isna().all() and m.chaikin.isna().all())
        self.assertFalse(m.cmf_cross.any() or m.chaikin_cross.any())
        self.assertFalse(np.isinf(m.select_dtypes(include="number")).any().any())

    def test_cross_is_an_event(self):
        s = pd.Series([np.nan, 1, 0, 1, 2, 1, -1, 0, 1])
        self.assertEqual(crossed_up(s, 0).tolist(),
                         [False, False, False, True, False, False, False, False, True])

    def test_study_uses_next_open_and_excludes_unfinished_windows(self):
        d = self.ind.iloc[:22].copy()
        flags = pd.DataFrame(False, index=d.index, columns=EVENTS)
        flags.loc[[0, 19], "elder"] = True
        study = event_study(d, flags)
        for h in (5, 10, 20):
            row = study[(study["Tín hiệu"] == EVENTS["elder"]) & (study["Phiên"] == h)].iloc[0]
            self.assertEqual(row["Số mẫu"], 1)
            self.assertAlmostEqual(row["TB"], d.close[h] / d.open[1] - 1)
        self.assertTrue(study.loc[study["Số mẫu"] == 0, "TB"].isna().all())

    def test_smc_waits_for_confirmed_pivots_and_wave_invalidation(self):
        close = np.array([12, 10, 13, 16, 14, 12, 14, 17], dtype=float)
        d = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=len(close)),
                          "close": close, "high": close + .1, "low": close - .1})
        lines = " ".join(structure_lines(d, window=1))
        self.assertIn("phá đỉnh", lines)
        self.assertIn("sóng 3", lines)
        d.loc[7, "low"] = 9
        self.assertNotIn("sóng 3", " ".join(structure_lines(d, window=1)))
        self.assertEqual(structure_lines(d.iloc[:3], window=1), [])

    def test_report_with_short_history(self):
        lines = " ".join(method_lines(self.ind.iloc[:5]))
        self.assertIn("chưa đủ 200 phiên", lines)
        self.assertIn("TSMOM", lines)
        self.assertNotIn("nan", lines.lower())
