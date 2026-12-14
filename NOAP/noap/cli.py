import argparse
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import yaml

from .deepseek import client_for, propose
from .core import Document, connect, environment
from .spmv import FRAMEWORKS
from .workflow import execute


def main():
    parser = argparse.ArgumentParser(prog="noap")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    commands.add_parser("model").add_argument("action", choices=["test"])
    commands.add_parser("framework").add_argument("action", choices=["list"])
    commands.add_parser("run").add_argument("--task", type=Path, required=True)
    commands.add_parser("report").add_argument("--task", required=True)
    commands.add_parser("history")
    args = parser.parse_args()
    root = Path(os.environ.get("NOAP_HOME", ".noap")).resolve()
    try:
        if args.command == "model":
            client = client_for()
            width, reason = propose(client, [2, 4, 8], {"rows": 8192, "entries_per_row": 17})
            print(f"{client.model} OK  unroll={width}  {reason}")
            return
        if args.command == "doctor":
            print(json.dumps(environment(), indent=2))
            return
        if args.command == "framework":
            print(*FRAMEWORKS, sep="\n")
            return
        with closing(connect(root)) as db:
            if args.command == "run":
                task = Document.model_validate(yaml.safe_load(args.task.read_text())).task
                report = execute(db, root, task)
                for call in report.get("model_invocations", []):
                    print(f"{call['model']}  unroll={call['unroll']}  {call['reason']}")
                print(f"Run {report['run']}   best unroll={report['best_unroll']}   "
                      f"speedup={report['speedup']:.3f}x")
                print(root / report["run"] / "report.json")
                if sum(r["status"] == "verified" for r in report["results"].values()) < 2:
                    parser.error("Only the baseline passed. Review report.json")
            elif args.command == "history":
                for row in db.execute("SELECT created,run,state,detail FROM events ORDER BY seq"):
                    print(*row)
            else:
                row = db.execute("SELECT run FROM events WHERE run=? OR task=? ORDER BY seq DESC LIMIT 1",
                                 (args.task, args.task)).fetchone()
                if not row:
                    parser.error("Unknown task or run ID")
                events = db.execute("SELECT state,detail FROM events WHERE run=? ORDER BY seq", row)
                path = root / row[0] / "report.json"
                data = json.loads(path.read_text()) if path.exists() else {"run": row[0]}
                data["events"] = list(events)
                print(json.dumps(data, indent=2, ensure_ascii=False))
    except (OSError, ValueError, RuntimeError, sqlite3.Error, yaml.YAMLError,
            subprocess.SubprocessError) as exc:
        parser.error(str(exc))
