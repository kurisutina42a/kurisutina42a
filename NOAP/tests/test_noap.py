import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from noap.core import Document, connect
from noap.spmv import prepare, verify
from noap.workflow import execute


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = connect(self.root)
        self.addCleanup(self.db.close)
        example = Path(__file__).resolve().parents[1] / "tasks/local_spmv.yaml"
        self.task = Document.model_validate(yaml.safe_load(example.read_text())).task

    def test_incomplete_output_rejected(self):
        case = prepare([0, 0, 1], [0], [1], [2])
        with self.assertRaises(ValueError):
            verify(lambda *args: None, [case])

    def test_bad_candidate_excluded(self):
        from noap.spmv import CustomCSR
        source = CustomCSR.source

        def faulty(width):
            code = source(width)
            return code.replace("y[r] =", "y[r] = 1 +") if width == 2 else code

        with patch.object(CustomCSR, "source", side_effect=faulty):
            report = execute(self.db, self.root, self.task)
        self.assertEqual(report["results"][2]["status"], "incorrect")
        self.assertNotIn("median_ns", report["results"][2])
        self.assertIn(report["best_unroll"], [1, 4, 8])

    def test_failed_baseline_stops_timing(self):
        with patch("noap.workflow.verify", side_effect=ValueError("invalid baseline")), \
                patch("noap.workflow.benchmark") as timing:
            with self.assertRaises(ValueError):
                execute(self.db, self.root, self.task)
            timing.assert_not_called()
        state, = self.db.execute("SELECT state FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        self.assertEqual(state, "FAILED")
