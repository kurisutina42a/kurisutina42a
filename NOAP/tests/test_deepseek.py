import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from noap.core import Document, connect
from noap.deepseek import client_for, propose
from noap.workflow import execute


def response(width):
    function = dict(name="choose_unroll", arguments=json.dumps(dict(unroll=width, reason="测试")))
    message = dict(role="assistant", tool_calls=[dict(type="function", function=function)])
    choice = dict(message=message, finish_reason="tool_calls")
    return io.BytesIO(json.dumps(dict(choices=[choice], usage={"total_tokens": 42})).encode())


@patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-only"})
class ModelTest(unittest.TestCase):
    def test_feedback(self):
        path = Path(__file__).resolve().parents[1] / "tasks/deepseek_spmv.yaml"
        task = Document.model_validate(yaml.safe_load(path.read_text())).task
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = connect(root)
            self.addCleanup(db.close)
            with patch("spmv_agent.urlopen", side_effect=[response(4), response(8)]) as send:
                report = execute(db, root, task)
            payload = json.loads(send.call_args.args[0].data)
            context = json.loads(payload["messages"][1]["content"])
            self.assertGreater(context["measurements"]["4"]["median_ns"], 0)
            self.assertEqual(set(report["results"]), {1, 4, 8})
            self.assertEqual(report["model_invocations"][1]["usage"]["total_tokens"], 42)
            self.assertNotIn("test-only", json.dumps(report))

    def test_unavailable_choice(self):
        with patch("spmv_agent.urlopen", return_value=response(4)):
            with self.assertRaises(RuntimeError):
                propose(client_for(), [2, 8], {})

    def test_missing_key(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                client_for()
