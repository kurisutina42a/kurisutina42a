import platform
import sqlite3
import subprocess
import sys
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Target(Config):
    hardware: Literal["local"] = "local"
    compiler: Literal["cc"] = "cc"
    runtime: Literal["serial"] = "serial"


class Matrix(Config):
    rows: int = Field(ge=1, le=200000)
    entries_per_row: int = Field(ge=1, le=256)
    seed: int = 42

    @model_validator(mode="after")
    def validate_size(self):
        if self.entries_per_row > self.rows or self.rows * self.entries_per_row > 2000000:
            raise ValueError("Require entries_per_row <= rows and at most 2 million entries")
        return self


class Planner(Config):
    provider: Literal["deepseek"]
    model: str | None = Field(default=None, min_length=1)
    rounds: int = Field(default=2, ge=1, le=3)


class Task(Config):
    planner: Planner | None = None
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    type: Literal["operator_optimization"]
    framework: str
    operator: Literal["sparse.spmv"]
    target: Target = Target()
    matrix: Matrix
    candidates: list[Literal[2, 4, 8]] = Field(min_length=1, max_length=3)
    warmup: int = Field(default=3, ge=1, le=100)
    measured: int = Field(default=11, ge=3, le=1000)


class Document(Config):
    task: Task


def environment():
    compiler = subprocess.check_output(["cc", "--version"], text=True, timeout=10)
    return dict(system=platform.platform(), arch=platform.machine(),
                python=sys.version.split()[0], compiler=compiler.splitlines()[0],
                sqlite=sqlite3.sqlite_version)


def connect(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "tasks.sqlite3")
    db.execute("""CREATE TABLE IF NOT EXISTS events (
        seq INTEGER PRIMARY KEY, run TEXT, task TEXT, state TEXT, detail TEXT,
        created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return db


def record(db, run, task, state, detail=""):
    with db:
        db.execute("INSERT INTO events(run,task,state,detail) VALUES(?,?,?,?)",
                   (run, task, state, detail))
