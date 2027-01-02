import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from ram_fi.evidence import sha256, write_json
from ram_fi.review import REVIEW
from tools.freeze_challenge import load_cases
from tools.score_challenge import score_one, summarize_rows, verified_cases


class ChallengeTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.inventory = self.root / "cases.jsonl"

    def file(self, case_id, data, **fields):
        path = f"{case_id}.mp4"
        (self.root / path).write_bytes(data)
        return dict(
            case_id=case_id, path=path, source_group=case_id,
            authorization="fixture", dataset="fixture", bucket="diagnostic",
            set="generated_video", label=0, **fields,
        )

    def write_cases(self, *rows):
        self.inventory.write_text("\n".join(json.dumps(row) for row in rows))

    def test_freeze_binds_private_input(self):
        original = self.file("original", b"first")
        derivative = self.file("copy", b"second", parent_id="original", transform="platform")
        derivative["source_group"] = original["source_group"]
        self.write_cases(original, derivative)
        freeze = self.root / "freeze.json"
        write_json(freeze, load_cases(self.inventory, self.root))
        digest = sha256(freeze)
        self.assertEqual(len(verified_cases(freeze, digest, self.root, "diagnostic")), 2)
        (self.root / derivative["path"]).write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "media no longer matches"):
            verified_cases(freeze, digest, self.root, "diagnostic")

    def test_duplicate_and_cross_bucket_identity_rejected(self):
        first = self.file("first", b"same", identities=["subject"])
        second = self.file("second", b"same")
        self.write_cases(first, second)
        with self.assertRaisesRegex(ValueError, "duplicate content"):
            load_cases(self.inventory, self.root)
        second = self.file("second", b"different", identities=["subject"])
        second["bucket"] = "holdout"
        self.write_cases(first, second)
        with self.assertRaisesRegex(ValueError, "identity crosses"):
            load_cases(self.inventory, self.root)

    def test_partial_decode_never_becomes_a_clip_score(self):
        case = self.file("test", b"fixture")
        meta = dict(duration=180, analyzed_seconds=120, video_codec="h264", audio_inventory=[], sampled_frames=360, truncated=True)
        panel = SimpleNamespace(widths={"gend_pe": 41})
        with patch("tools.score_challenge.extract", return_value=(meta, [])):
            row = score_one(self.root / case["path"], case, panel, None, None, {}, True)
        self.assertEqual(row["assessment"], REVIEW)
        self.assertEqual(row["scores"], {"gend_pe": None, "fusion": None})

    def test_comparison_uses_matched_denominator(self):
        common = dict(set="generated_video", parent_id=None, assessment=REVIEW)
        rows = [
            dict(common, label=0, scores={"fusion": 0.2, "gend_pe": 0.3}),
            dict(common, label=1, generator="test", scores={"fusion": None, "gend_pe": 0.8}),
        ]
        data = summarize_rows(rows, {"fusion": 0.5, "gend_pe": 0.5})["generated_video/original"]
        self.assertEqual(data["review"], 2)
        self.assertEqual(data["methods"]["fusion"]["unavailable"], 1)
        self.assertEqual(data["methods"]["matched_with_gend_pe"]["gend_pe"]["n"], 1)
        self.assertIsNone(data["methods"]["matched_with_gend_pe"]["gend_pe"]["roc_auc"])
