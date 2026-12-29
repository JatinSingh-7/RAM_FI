import json
from pathlib import Path
import tempfile
import unittest

import torch

from ram_fi.data import read_cache
from ram_fi.evidence import write_json
from ram_fi.metrics import summarize
from ram_fi.train import train, evaluate, has_local_supervision


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.cache = self.base/"cache.json"
        self.rows = []
        for subset in ("train","val","test"):
            for label in [0,1]:
                key = subset+str(label)
                self.rows.append(dict(id=key,group=key,label=label,split=subset,
                    sha256=key,license="test fixture",authorized=True,dataset="fixture",
                    windows=[dict(start=0, experts={"a":[label,.8],"b":[.4,.6]})]))
        self.data = dict(schema=1,widths={"a":2,"b":2},pipeline={},records=self.rows)

    def test_optimizer_checkpoint_and_evaluation(self):
        write_json(self.cache,self.data)
        train(self.cache,self.base/"fit",epochs=2,hidden=16)
        r = evaluate(self.cache,self.base/"fit"/"fusion.pt",self.base/"test",repeats=5)
        self.assertEqual(r["metrics"]["n"],2)
        self.assertEqual(set(r["ablations"]),{"a","b"})
        self.assertEqual(len(json.loads((self.base/"test"/"scores.json").read_text())),2)

    def test_local_supervision_requires_both_classes(self):
        negative = self.rows[0]["windows"][0]
        unknown = self.rows[1]["windows"][0]
        negative["target"] = 0
        unknown["target"] = -1
        self.assertFalse(has_local_supervision(self.rows[:2]))
        unknown["target"] = 1
        self.assertTrue(has_local_supervision(self.rows[:2]))
        unknown["experts"] = {}
        self.assertFalse(has_local_supervision(self.rows[:2]))

    def test_leakage(self):
        self.rows[0]["group"] = self.rows[2]["group"]
        write_json(self.cache,self.data)
        with self.assertRaises(ValueError):
            read_cache(self.cache)

    def test_metrics(self):
        self.assertEqual(summarize([1,0],[.5,.5])["eer"],.5)
        self.assertEqual(summarize([1,0],[.5,.5])["roc_auc"],.5)
        self.assertIsNone(summarize([0],[.1])["roc_auc"])
        self.assertAlmostEqual(summarize([0,0,1,1],[.1,.4,.35,.8])["roc_auc"],.75)
