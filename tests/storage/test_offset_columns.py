from __future__ import annotations

import sqlite3

from src.storage.schema import init_schema


def test_pairings_has_the_offset_columns(conn):
    cols = {row[1] for row in conn.execute("PRAGMA table_info(pairings)")}
    assert {"a_offset", "b_offset"} <= cols


def test_migration_adds_offsets_to_a_pre_feature_database():
    """A db created before the feature gets the columns added, not recreated."""
    c = sqlite3.connect(":memory:")
    init_schema(c)
    # Simulate the old shape by rebuilding the table without the offset columns.
    c.executescript("""
        DROP TABLE pairings;
        CREATE TABLE pairings (
            run_id INTEGER NOT NULL, round_idx INTEGER NOT NULL, pair_idx INTEGER NOT NULL,
            a_id TEXT NOT NULL, b_id TEXT NOT NULL, finished INTEGER NOT NULL DEFAULT 1,
            a_number INTEGER, b_number INTEGER, a_outcome TEXT,
            PRIMARY KEY (run_id, round_idx, pair_idx));
        INSERT INTO pairings VALUES (1, 1, 0, 'A', 'B', 1, 4, 5, 'CD');
    """)
    init_schema(c)                       # re-running the schema migrates in place
    cols = {row[1] for row in c.execute("PRAGMA table_info(pairings)")}
    assert {"a_offset", "b_offset"} <= cols
    row = c.execute("SELECT a_number, b_number, a_offset, b_offset FROM pairings").fetchone()
    assert row == (4, 5, None, None)     # the old row survives, offsets NULL
    c.close()


def test_offsets_round_trip(conn):
    conn.execute(
        "INSERT INTO pairings(run_id, round_idx, pair_idx, a_id, b_id, finished, "
        "a_number, b_number, a_offset, b_offset, a_outcome) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (1, 1, 0, "A", "B", 1, 11, 5, 6, 2, "DC"))
    conn.commit()
    assert conn.execute("SELECT a_offset, b_offset FROM pairings").fetchone() == (6, 2)


def test_aborted_pairing_keeps_null_offsets(conn):
    conn.execute(
        "INSERT INTO pairings(run_id, round_idx, pair_idx, a_id, b_id, finished) "
        "VALUES (?,?,?,?,?,?)", (1, 1, 0, "A", "B", 0))
    conn.commit()
    assert conn.execute("SELECT a_offset, b_offset FROM pairings").fetchone() == (None, None)
