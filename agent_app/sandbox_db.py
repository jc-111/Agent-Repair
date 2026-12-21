"""Local SQLite sandbox for the support agent. Seeded with made-up data; nothing leaves this file."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE customers (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE, tier TEXT NOT NULL);
CREATE TABLE orders (
    id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(id), status TEXT NOT NULL,
    total_cents INTEGER NOT NULL, placed_on TEXT NOT NULL, items TEXT NOT NULL);
CREATE TABLE tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT NOT NULL REFERENCES customers(id),
    order_id TEXT REFERENCES orders(id), category TEXT NOT NULL, priority TEXT NOT NULL,
    subject TEXT NOT NULL, description TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE cancellations (
    order_id TEXT PRIMARY KEY REFERENCES orders(id), reason TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE idempotency (
    key TEXT PRIMARY KEY, tool TEXT NOT NULL, result TEXT NOT NULL, created_at TEXT NOT NULL);
"""

CUSTOMERS = [
    ("C-1001", "Maria Lopez", "maria.lopez@example.com", "standard"),
    ("C-1002", "James Chen", "james.chen@example.com", "premium"),
    ("C-1003", "Aisha Khan", "aisha.khan@example.com", "standard"),
]

ORDERS = [
    ("ORD-1001", "C-1001", "delivered", 4599, "2026-11-02", "Desk lamp"),
    ("ORD-1002", "C-1001", "shipped", 12900, "2026-12-10", "Office chair"),
    ("ORD-1003", "C-1002", "delivered", 8950, "2026-11-28", "Ceramic vase, set of 2"),
    ("ORD-1004", "C-1002", "delivered", 2499, "2026-12-01", "Phone case"),
    ("ORD-1005", "C-1002", "delivered", 15900, "2026-12-05", "Wireless headphones"),
    ("ORD-1006", "C-1003", "processing", 3200, "2026-12-18", "Notebook, pack of 5"),
    ("ORD-1007", "C-1003", "processing", 7400, "2026-12-19", "Running shoes"),
    ("ORD-1008", "C-1003", "cancelled", 1999, "2026-12-03", "Water bottle"),
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=5, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def reset(path) -> Path:
    """Delete and re-seed the sandbox database."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with closing(connect(path)) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute("BEGIN")
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", CUSTOMERS)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", ORDERS)
        conn.execute("COMMIT")
    return path


def ensure(path) -> Path:
    path = Path(path)
    return path if path.exists() else reset(path)


def query(path, sql: str, params=()) -> list[dict]:
    with closing(connect(path)) as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def idempotent_write(path, key: str, tool: str, write) -> dict:
    """Run write(conn) -> dict once per key, in one transaction with the key record.

    A key seen before returns the stored result with "replayed": True and writes nothing.
    write may raise; the transaction is then rolled back and no key is stored.
    """
    with closing(connect(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
            if row:
                conn.execute("ROLLBACK")
                return {**json.loads(row["result"]), "replayed": True}
            result = write(conn)
            conn.execute("INSERT INTO idempotency VALUES (?, ?, ?, ?)", (key, tool, json.dumps(result), now()))
            conn.execute("COMMIT")
            return result
        except BaseException:
            conn.execute("ROLLBACK")
            raise
