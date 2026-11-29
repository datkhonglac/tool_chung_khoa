from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vnsa.paper.demo import demo
from vnsa.paper.engine import advance
from vnsa.paper.journal import files, read, run
from vnsa.paper.policy import LABELS, Policy


def snapshot(i, gap=0., move=0.):
    day = date(2026, 1, 5) + timedelta(days=i)
    price = 10000 * (1 + gap)
    quote = dict(open=price, close=price*(1+move), raw_open=price, raw_close=price*(1+move),
                 anchor=10000, prev_close=10000, anchor_day=str(day-timedelta(days=1)), volume=1e6,
                 adv=1e10, sector="A", band=.07, signal=True, ta=80., fa=80., fair=12000.,
                 macro=.5, market=.4, blocked="")
    return dict(day=str(day), prev_day=str(day-timedelta(days=1)), index=1000.,
                open_time=f"{day}T09:00:00+07:00", observed=f"{day}T16:00:00+07:00",
                quotes={"AAA": quote}, universe=["AAA"], mode="live")


class PaperTests(unittest.TestCase):
    def test_next_open_and_missing_session(self):
        cfg = Policy()
        first = advance([], snapshot(0), cfg)
        self.assertEqual(first["books"]["blend"]["positions"], {})
        second = advance([first], snapshot(1, .02, .03), cfg)
        fill = second["books"]["blend"]["fills"][0]
        self.assertEqual(fill["price"], 10200)
        self.assertAlmostEqual(second["books"]["blend"]["daily"], fill["filled"]*.03-fill["costs"])
        for snap in (snapshot(1, .07), snapshot(3)):
            b = advance([first], snap, cfg)["books"]["blend"]
            self.assertEqual(b["fills"][0]["filled"], 0)
            self.assertEqual(b["nav"], cfg.capital)
        first["observed"] = snapshot(1)["observed"]
        self.assertEqual(advance([first], snapshot(1), cfg)["books"]["fa"]["fills"][0]["filled"], 0)

    def test_stale_mark_and_adjusted_history(self):
        cfg = Policy()
        a = advance([], snapshot(0), cfg)
        b = advance([a], snapshot(1), cfg)
        missing = snapshot(2)
        missing["quotes"] = {}
        c = advance([a,b], missing, cfg)
        self.assertEqual(b["books"]["fa"]["nav"], c["books"]["fa"]["nav"])
        resumed = snapshot(3)
        resumed["quotes"]["AAA"].update(anchor_day=b["day"], anchor=5000., open=5000.,
                                        close=5500., raw_open=5000., raw_close=5500.)
        d = advance([a,b,c], resumed, cfg)
        self.assertAlmostEqual(d["books"]["fa"]["daily"], b["books"]["fa"]["positions"]["AAA"]["value"]*.1)

    def test_sale_cash_waits_two_sessions(self):
        cfg = Policy(interval=3)
        h = []
        for i in range(7):
            snap = snapshot(i)
            if i >= 3:
                snap["quotes"]["AAA"]["blocked"] = "tạm dừng mua mới"
            h.append(advance(h, snap, cfg))
        sold, wait, available = [x["books"]["fa"] for x in h[4:]]
        self.assertFalse(sold["positions"])
        self.assertGreater(sold["settling"][0]["amount"], 0)
        self.assertEqual(wait["cash"], sold["cash"])
        self.assertEqual(available["settling"], [])
        self.assertAlmostEqual(available["nav"], available["cash"])

    def test_atomic_repeat_and_config_guard(self):
        with TemporaryDirectory() as root:
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(lambda _: run(root, lambda prev: snapshot(0)), range(2)))
            self.assertEqual(len(files(root)), 1)
            with self.assertRaises(ValueError):
                run(root, lambda prev: snapshot(0), Policy(capital=50000000))
            with self.assertRaises(ValueError):
                run(root, lambda prev: {**snapshot(1),"mode":"demo"})
            self.assertEqual(len(files(root)), 1)

    def test_demo_reconciles_every_book_and_forward_selection(self):
        cfg = Policy()
        with TemporaryDirectory() as root:
            demo(root, cfg)
            h = [read(p) for p in files(root)]
            self.assertEqual(len(h), 85)
            self.assertIn("DỮ LIỆU MINH HỌA", (Path(root)/"README.md").read_text(encoding="utf-8"))
            self.assertTrue(all(x["chosen"] == "blend" for x in h[:60]))
            self.assertIn("metrics", h[60]["learning"])
            self.assertTrue(any(b["fills"] for x in h for b in x["books"].values()))
            for x in h:
                self.assertEqual(set(x["books"]), set(LABELS))
                for b in x["books"].values():
                    unrealized = sum(p["value"]-p["basis"] for p in b["positions"].values())
                    self.assertAlmostEqual(b["nav"]-cfg.capital, b["realized"]+unrealized, places=4)
                    self.assertAlmostEqual(b["daily"], sum(b["attribution"].values()), places=4)
                    self.assertAlmostEqual(b["daily"], sum(b["effects"].values()), places=4)
                    self.assertGreaterEqual(b["cash"], -.001)

    def test_missing_macro_and_sector_cap(self):
        snap = snapshot(0)
        q = snap["quotes"]["AAA"]
        q["macro"] = None
        for s in ["BBB","CCC","DDD"]:
            snap["quotes"][s] = deepcopy(q)
            snap["universe"].append(s)
        b = advance([], snap, Policy())["books"]
        self.assertEqual(b["macro"]["orders"], [])
        self.assertAlmostEqual(sum(b["blend"]["decision"]["targets"].values()), .35)
        self.assertAlmostEqual(sum(b["sector_cap"]["decision"]["targets"].values()), .175)
