import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from ram_fi.context import align, provenance, temporal
from ram_fi.data import collate, govern
from ram_fi.evidence import sha256
from ram_fi.fusion import Architecture, Fusion
from ram_fi.metrics import localization, summarize
from ram_fi.official import ResearchPanel
from ram_fi.review import HIGH, LOW, REVIEW, assess, log_action, review_intervals, study


class ResearchTests(unittest.TestCase):
    def test_prepare_round_trip(self):
        from ram_fi.cli import main
        from ram_fi.data import read_manifest

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.jsonl"
            target = root / "approved" / "data.jsonl"
            (root / "clip.wav").write_bytes(b"fixture")
            row = dict(
                sample_id="id", media_path="clip.wav", project_split="test",
                label_video=0, source_video_id="group", license_reference="fixture",
                dataset="test", authorized=True,
            )
            source.write_text(json.dumps(row))
            with patch("sys.argv", ["ram-fi", "prepare", str(source), str(target)]):
                main()
            self.assertEqual(read_manifest(target)[0]["path"], (root / "clip.wav").resolve())

    def test_holdout(self):
        for split in ("train", "val", "cal"):
            with self.assertRaises(ValueError):
                govern(dict(dataset="DF26/DF26", project_split=split))
        with self.assertRaises(ValueError):
            govern(dict(official_split="test", split="train"))
        with self.assertRaises(ValueError):
            govern(dict(expert_fit="in_sample"))

    def test_missing_expert(self):
        panel = ResearchPanel()
        with patch("ram_fi.official.asset", side_effect=ValueError("absent")):
            features, _ = panel.run([], np.ones(10000))
        self.assertEqual(features, {})
        self.assertEqual(panel.details["aasist_l"]["status"], "UNAVAILABLE")
        self.assertIsNone(panel.details["aasist_l"]["logits"])

    def test_scaler(self):
        records = [
            dict(label=1, windows=[dict(start=0, experts={"a": [z, 0.8]})])
            for z in (2.0, 4.0)
        ]
        batch = collate(records, {"a": 2, "b": 2}, True)
        model = Fusion(Architecture({"a": 2, "b": 2}, hidden=16, version=2))
        model.fit_scaler([batch])
        self.assertEqual(model.center[0, 0], 3)
        self.assertEqual(model.scale[1, 0], 1)
        self.assertTrue((batch[-1] == -1).all())
        self.assertTrue(torch.isfinite(model(*batch[:3], batch[-2])["logit"]).all())

    def test_no_credentials(self):
        with TemporaryDirectory() as root:
            image = Path(root) / "photo.jpg"
            Image.new("RGB", (80, 80)).save(image)
            self.assertEqual(provenance(image)["status"], "ABSENT")

    def test_temporal(self):
        with TemporaryDirectory() as d:
            source = Path(d) / "video"
            source.write_bytes(b"analytic fixture")
            digest = sha256(source)
            (Path(d) / (digest + ".json")).write_text(
                json.dumps(
                    dict(
                        sha256=digest,
                        model="batfd_plus_default",
                        checkpoint_sha256="a" * 64,
                        cfr_verified=True,
                        fps=25,
                        proposals=[[0.8, 25, 50]],
                    )
                )
            )
            meta = dict(fps=25, audio_streams=1, truncated=False, analyzed_seconds=3.0)
            self.assertEqual(temporal(source, meta, d)["proposals"][0]["start"], 1.0)
            meta["fps"] = 30
            self.assertEqual(temporal(source, meta, d)["status"], "UNAVAILABLE")

    def test_alignment(self):
        f = lambda i: (i, i + 1, {"image": np.eye(6)[i]})
        ref = list(map(f, range(5)))
        match = align([f(1), f(2), f(5), f(4)], ref)
        self.assertEqual(match["coverage"], 0.75)
        self.assertEqual(match["unmatched"], [[5, 6]])
        self.assertIsNone(align([f(5)], ref))

    def test_diagnostic_ap(self):
        r = localization({"v": [[0.0, 2.0]]}, {"v": [[0.9, 0.0, 2.0], [0.8, 0.0, 2.0]]})
        self.assertEqual(r["0.95"]["ap"], 1.0)
        self.assertIsNone(localization({}, {}))
        self.assertEqual(summarize([0, 1], [1.0, 0.0])["fnr"], 1.0)

    def test_abstention(self):
        for p, label in ((0.95, HIGH), (0.49, REVIEW), (0.1, LOW)):
            self.assertEqual(
                assess(
                    [dict(experts={"a": [0, 1]})],
                    dict(fake_probability=p, threshold=0.5),
                    True,
                    [],
                    {},
                )["label"],
                label,
            )
        w = dict(experts={"a": [4.0, 1], "b": [-4.0, 1]})
        self.assertEqual(
            assess([w], dict(fake_probability=0.9, threshold=0.5), True, [], {})[
                "label"
            ],
            REVIEW,
        )

    def test_hysteresis(self):
        w = [
            dict(start=i, end=i + 2, experts={"a": [n]})
            for i, n in enumerate([2.0, 0.6, -3.0, 1.0])
        ]
        self.assertEqual(review_intervals(w, "a")[0]["end"], 3)

    def test_review(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "audit.jsonl"
            log_action(path, "a", "operator", "viewed", "review")
            self.assertEqual(json.loads(path.read_text())["actor"], "operator")
        # Simulated timing fixture only.
        data = [
            dict(
                case_id="A",
                condition=s,
                seconds=t,
                decision=0,
                truth=0,
                confidence=3,
                escalated=False,
            )
            for s, t in [("manual", 10), ("assisted", 8)]
        ]
        self.assertAlmostEqual(study(data)["median_reduction_pct"], 20.0)
