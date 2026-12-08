"""The SQL warehouse: load the raw source systems, build silver and gold layers, run quality checks.

SQLite from the standard library, so nothing extra to install. The layers mirror the usual
bronze / silver / gold layout of a data platform: raw tables as delivered, cleaned and joined
tables, then a tidy analysis table.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

SQL_DIR = Path(__file__).parent / "sql"
NOT_LOADED = {"truth_demand"}  # the real demand is never visible to the warehouse or the models


class DataQualityError(RuntimeError):
    """Raised when one or more data-quality checks fail."""


def build_warehouse(tables: dict[str, pd.DataFrame], db_path: str | Path = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    for name, df in tables.items():
        if name not in NOT_LOADED:
            df.to_sql(name, conn, index=False, if_exists="replace")
    for sql_file in sorted(SQL_DIR.glob("0[12]_*.sql")):
        conn.executescript(sql_file.read_text())
    conn.commit()
    return conn


def _parse_checks(text: str) -> dict[str, str]:
    blocks = re.split(r"^-- check:\s*(\S+)\s*$", text, flags=re.MULTILINE)
    return {name: re.sub(r"^--.*$", "", sql, flags=re.MULTILINE).strip() for name, sql in zip(blocks[1::2], blocks[2::2])}


def run_checks(conn: sqlite3.Connection) -> dict[str, int]:
    checks = _parse_checks((SQL_DIR / "03_checks.sql").read_text())
    return {name: int(conn.execute(sql).fetchone()[0]) for name, sql in checks.items()}


def assert_quality(conn: sqlite3.Connection) -> dict[str, int]:
    results = run_checks(conn)
    failed = {k: v for k, v in results.items() if v != 0}
    if failed:
        raise DataQualityError(f"data-quality checks failed: {failed}")
    return results


def read_table(conn: sqlite3.Connection, name: str) -> pd.DataFrame:
    return pd.read_sql_query(f"SELECT * FROM {name}", conn)
