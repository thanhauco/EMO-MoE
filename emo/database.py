"""
Async SQLite persistence for the EMO MoE demo.
Tables: experiments, expert_snapshots, config
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiosqlite

DB_PATH = Path(__file__).parent / "emo.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,
    config      TEXT NOT NULL DEFAULT '{}',
    result_json TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    step          INTEGER NOT NULL,
    loss          REAL,
    routing_entropy REAL,
    load_balance  REAL,
    domain_alignment REAL
);

CREATE TABLE IF NOT EXISTS config (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


async def init_db(path: Optional[Path] = None) -> None:
    async with aiosqlite.connect(str(path or DB_PATH)) as db:
        await db.executescript(_SCHEMA)
        await db.commit()


async def save_experiment(
    kind: str, config: dict, result: dict, created_at: str,
    training_curve: Optional[List[dict]] = None,
    path: Optional[Path] = None,
) -> int:
    async with aiosqlite.connect(str(path or DB_PATH)) as db:
        cur = await db.execute(
            "INSERT INTO experiments (kind, config, result_json, created_at) VALUES (?,?,?,?)",
            (kind, json.dumps(config), json.dumps(result, default=str), created_at),
        )
        exp_id = cur.lastrowid
        if training_curve:
            await db.executemany(
                """INSERT INTO training_log
                   (experiment_id, step, loss, routing_entropy, load_balance, domain_alignment)
                   VALUES (?,?,?,?,?,?)""",
                [(exp_id, s.get("step", i), s.get("loss"), s.get("routing_entropy"),
                  s.get("load_balance"), s.get("domain_alignment"))
                 for i, s in enumerate(training_curve)],
            )
        await db.commit()
        return exp_id


async def get_experiments(limit: int = 20, path: Optional[Path] = None) -> List[dict]:
    async with aiosqlite.connect(str(path or DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute_fetchall(
            "SELECT id, kind, config, created_at FROM experiments ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in rows]


async def get_stats(path: Optional[Path] = None) -> dict:
    async with aiosqlite.connect(str(path or DB_PATH)) as db:
        total = (await db.execute_fetchall("SELECT COUNT(*) FROM experiments"))[0][0]
        by_kind = await db.execute_fetchall(
            "SELECT kind, COUNT(*) FROM experiments GROUP BY kind"
        )
        total_steps = (await db.execute_fetchall("SELECT COUNT(*) FROM training_log"))[0][0]
        return {
            "total_experiments": total,
            "by_kind": {row[0]: row[1] for row in by_kind},
            "total_training_steps": total_steps,
        }


async def reset_db(path: Optional[Path] = None) -> None:
    async with aiosqlite.connect(str(path or DB_PATH)) as db:
        await db.execute("DELETE FROM training_log")
        await db.execute("DELETE FROM experiments")
        await db.commit()
