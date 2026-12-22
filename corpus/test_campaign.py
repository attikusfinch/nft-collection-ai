import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from config import THEMES, VIEWS, texts
from generate import sample
from curation import Selection, reject, luma


class TestCorpus(unittest.TestCase):
    def test_balanced(self):
        self.assertEqual(len(THEMES), 60)
        self.assertEqual(len(texts()), len(THEMES) * len(VIEWS))
        self.assertEqual(
            len({sample(t, r)["seed"] for t in THEMES for r in range(650)}), 60 * 650
        )
        for ix, t in enumerate(THEMES):
            self.assertEqual(
                {sample(t, r)["prompt"] for r in range(len(VIEWS))},
                set(range(ix, len(texts()), 60)),
            )

    def test_eyewear_extension(self):
        from config import EYEWEAR_START, eyewear_texts

        n = len(texts())
        extra = eyewear_texts()
        self.assertLess(sample(55, EYEWEAR_START - 1)["prompt"], n)
        self.assertEqual(
            {sample(55, EYEWEAR_START + i)["prompt"] for i in range(len(extra))},
            set(range(n, n + len(extra))),
        )
        self.assertTrue(
            all(sample(t, EYEWEAR_START)["prompt"] < n for t in THEMES if t != 55)
        )

    def good(self, r):
        return dict(
            sample(0, r),
            face=True,
            box=[0, 0, 50, 50],
            defects=[],
            quality=0.95,
            rank=1,
            cat=0.1,
            coat=0.02,
            scene=0.02,
            light=[10, 160],
        )

    def test_gates(self):
        self.assertIsNone(reject(self.good(0)))
        for attr, value in [
            ("defects", ["split"]),
            ("quality", 0.1),
            ("light", [0, 40]),
            ("scene", -0.08),
            ("coat", -0.05),
            ("cat", -0.1),
            ("box", [0, 0, 16, 16]),
        ]:
            self.assertIsNotNone(reject(dict(self.good(0), **{attr: value})), attr)

    def test_alignment(self):
        from composition import measure

        rng = np.random.default_rng(903)
        pic = rng.integers(0, 256, (128, 128), dtype=np.uint8)
        batch = np.stack([pic, np.roll(pic[:, ::-1], 8, axis=0), pic])
        result = measure(batch, np.array([0, 1, 3]))
        self.assertEqual((result["close_pairs"], result["separated"]), (1, 2))

    def test_global_split(self):
        from split import conflicts, separate

        rng = np.random.default_rng(448)
        x = rng.integers(0, 256, (4, 128, 128), dtype=np.uint8)
        x[3] = np.roll(x[0, :, ::-1], 8, axis=1)
        adj = conflicts(x, block=3)
        self.assertTrue(adj[0, 3] and adj[3, 0])
        keep = separate(adj, np.array([0.6, 0.7, 0.7, 0.9]), np.arange(4))
        self.assertEqual(keep.tolist(), [False, True, True, True])

    def test_campaign_resume(self):
        from argparse import Namespace
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import ExitStack
        import json
        import campaign

        class FakeRenderer:
            def __init__(self, *args):
                pass

            def render(self, items):
                for s in items:
                    file = campaign.path(s)
                    if not file.exists():
                        a = np.random.default_rng(s["seed"]).integers(
                            0, 256, (128, 128, 3), dtype="u1"
                        )
                        file.write_bytes(a.tobytes())

        class FakeJudge:
            def __init__(self, *args):
                pass

            def score(_, items):
                for s in items:
                    row = dict(self.good(0), **s)
                    if s["theme"] == 1 and s["round"] == 0:
                        row["defects"] = ["split"]
                    yield row

        with (
            TemporaryDirectory() as tmp,
            ExitStack() as ctx,
            ThreadPoolExecutor(1) as worker,
        ):
            folder = Path(tmp)
            ctx.enter_context(patch("generate.OUTPUT", folder))
            ctx.enter_context(
                patch.multiple(
                    campaign,
                    OUTPUT=folder,
                    THEMES=[0, 1],
                    Selection=lambda n: Selection(n, None),
                    Judge=FakeJudge,
                    Renderer=FakeRenderer,
                    verify=lambda: None,
                    build=lambda: None,
                    setup=lambda side: [
                        campaign.path(sample(t, 0)).parent.mkdir(
                            parents=True, exist_ok=True
                        )
                        for t in [0, 1]
                    ],
                )
            )
            args = Namespace(target=2, limit=4, side=320, batch=2, judge="cpu")
            (folder / "STOP").touch()
            campaign.run(args, worker)
            self.assertEqual(
                json.loads((folder / "progress.json").read_text())["state"], "paused"
            )
            (folder / "STOP").unlink()
            for _ in range(2):
                campaign.run(args, worker)
                report = json.loads((folder / "progress.json").read_text())
                self.assertEqual(report["state"], "complete")
                with np.load(folder / "pool.npz") as f:
                    self.assertEqual(len(f["seeds"]), 4)
                self.assertEqual((report["generated"], report["accepted"]), (5, 4))
                self.assertEqual(len(list((folder / "raw").rglob("*.rgb"))), 5)

            before = {p: p.read_bytes() for p in (folder / "rounds").glob("*.json")}
            args.target = 3
            with self.assertRaises(ValueError):
                campaign.run(args, worker)
            args.extend = True
            campaign.run(args, worker)
            campaign.run(args, worker)
            self.assertTrue(all(p.read_bytes() == a for p, a in before.items()))
            with np.load(folder / "pool.npz") as f:
                self.assertEqual(len(set(f["seeds"])), 6)

    def test_replay(self):
        rng = np.random.default_rng(2)
        pics = rng.integers(0, 256, (12, 128, 128, 3), dtype="u1")
        pics[2] = pics[0, :, ::-1]
        rows = [self.good(i) for i in range(len(pics))]
        with (
            patch("curation.read", side_effect=lambda s: pics[s["round"]]),
            TemporaryDirectory() as d,
        ):
            for replay in [False, True]:
                sel = Selection(10, None)
                for s in rows:
                    sel.record(s, replay)
                self.assertEqual(sel.reasons, {"duplicate": 1, "quota": 1})
                self.assertEqual(rows[2]["reject"], "duplicate")
                sel.export(Path(d))
                with np.load(Path(d) / "pool.npz") as f:
                    self.assertEqual(f["x"].shape, (10, 128, 128))
                    self.assertEqual(f["held"].sum(), 1)
                    self.assertEqual(len(set(f["names"])), 10)
                    np.testing.assert_array_equal(f["x"][0], luma(pics[0]))


if __name__ == "__main__":
    unittest.main()
