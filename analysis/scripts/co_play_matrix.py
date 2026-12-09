"""Co-play matrix: who played whom, and in which rounds.

Reads an experiment .db and prints a symmetric players x players table whose
cells list the rounds each pair was matched together. Cells with two or more
rounds (repeat partners) are the interesting ones for reputation -- a pair can
only build reputation if it meets more than once -- so they are highlighted.

    uv run python analysis/scripts/co_play_matrix.py db/qwen/qwen16.db
    uv run python analysis/scripts/co_play_matrix.py big.db --run-id 516 --csv out.csv

If the database holds several runs, pass --run-id (the script lists them and
exits when the choice is ambiguous).
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
from collections import defaultdict
from itertools import combinations

_NUM_RE = re.compile(r"(\d+)\s*$")

# ANSI: bold yellow for repeat-partner cells.
_HL = "\033[1;33m"
_RESET = "\033[0m"


def _sort_key(agent_id: str) -> tuple[int, object]:
    """Sort by the trailing number ('Player 583' -> 583), else lexically."""
    m = _NUM_RE.search(agent_id)
    return (0, int(m.group(1))) if m else (1, agent_id)


def _short(agent_id: str) -> str:
    """Compact column header: the trailing number if there is one."""
    m = _NUM_RE.search(agent_id)
    return m.group(1) if m else agent_id


def _resolve_run(conn: sqlite3.Connection, run_id: int | None) -> tuple[int, str | None]:
    """Pick the run to analyse; bail out (after listing) if it is ambiguous."""
    runs = conn.execute("SELECT run_id, name FROM runs ORDER BY run_id").fetchall()
    if not runs:
        sys.exit("no runs in this database")
    if run_id is not None:
        for rid, name in runs:
            if rid == run_id:
                return rid, name
        sys.exit(f"run_id {run_id} not found; available: {[r[0] for r in runs]}")
    if len(runs) == 1:
        return runs[0]
    listing = "\n".join(f"  {rid}  {name}" for rid, name in runs)
    sys.exit(f"database holds {len(runs)} runs; pass --run-id one of:\n{listing}")


def _co_play(conn: sqlite3.Connection, run_id: int) -> dict[frozenset[str], list[int]]:
    """frozenset({a, b}) -> sorted rounds in which that pair was matched."""
    co: dict[frozenset[str], list[int]] = defaultdict(list)
    rows = conn.execute(
        "SELECT a_id, b_id, round_idx FROM pairings WHERE run_id = ? ORDER BY round_idx",
        (run_id,),
    )
    for a_id, b_id, rnd in rows:
        co[frozenset((a_id, b_id))].append(rnd)
    return {pair: sorted(rounds) for pair, rounds in co.items()}


def _cell(co: dict[frozenset[str], list[int]], a: str, b: str) -> list[int]:
    return co.get(frozenset((a, b)), []) if a != b else []


def render(agents: list[str], co: dict[frozenset[str], list[int]], color: bool) -> str:
    """The console table: row/column = players, cell = comma-joined rounds."""
    headers = [_short(a) for a in agents]
    # One shared column width: widest of headers and any cell content.
    body_w = max((len(",".join(map(str, _cell(co, a, b)))) for a in agents for b in agents), default=0)
    col_w = max(body_w, max((len(h) for h in headers), default=1), 1)
    label_w = max(len(a) for a in agents)

    def hl(text: str, on: bool) -> str:
        return f"{_HL}{text}{_RESET}" if (on and color) else text

    lines = [" " * label_w + " | " + " ".join(h.rjust(col_w) for h in headers)]
    lines.append("-" * label_w + "-+-" + "-".join("-" * col_w for _ in headers))
    for a in agents:
        cells = []
        for b in agents:
            rounds = _cell(co, a, b)
            text = ("." if a == b else ",".join(map(str, rounds))).rjust(col_w)
            cells.append(hl(text, on=len(rounds) >= 2))
        lines.append(a.rjust(label_w) + " | " + " ".join(cells))
    return "\n".join(lines)


def summarise(agents: list[str], co: dict[frozenset[str], list[int]]) -> str:
    n = len(agents)
    possible = n * (n - 1) // 2
    met = [pair for pair, r in co.items() if r]
    repeats = sorted(
        ((pair, r) for pair, r in co.items() if len(r) >= 2),
        key=lambda pr: (-len(pr[1]), sorted(pr[0])),
    )
    lines = [
        f"players: {n}   possible pairs: {possible}   pairs that met: {len(met)}",
        f"repeat-partner pairs (met >= 2 rounds): {len(repeats)}",
    ]
    for pair, rounds in repeats:
        a, b = sorted(pair, key=_sort_key)
        lines.append(f"  {a}  x  {b}   rounds {rounds}")
    return "\n".join(lines)


def write_csv(path: str, agents: list[str], co: dict[frozenset[str], list[int]]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([""] + agents)
        for a in agents:
            w.writerow([a] + [" ".join(map(str, _cell(co, a, b))) for b in agents])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Players x players co-play matrix (cells = shared rounds).")
    p.add_argument("db", help="path to the experiment .db")
    p.add_argument("--run-id", type=int, default=None, help="which run (required if the db has several)")
    p.add_argument("--csv", metavar="PATH", default=None, help="also write the matrix as CSV")
    p.add_argument("--no-color", action="store_true", help="disable ANSI highlighting of repeat partners")
    args = p.parse_args(argv)

    conn = sqlite3.connect(args.db)
    try:
        run_id, name = _resolve_run(conn, args.run_id)
        agents = [r[0] for r in conn.execute(
            "SELECT agent_id FROM agents WHERE run_id = ?", (run_id,))]
        agents.sort(key=_sort_key)
        co = _co_play(conn, run_id)
    finally:
        conn.close()

    color = not args.no_color and sys.stdout.isatty()
    print(f"run {run_id}" + (f"  ({name})" if name else ""))
    print()
    print(render(agents, co, color))
    print()
    print(summarise(agents, co))
    if args.csv:
        write_csv(args.csv, agents, co)
        print(f"\nCSV written to {args.csv}")


if __name__ == "__main__":
    main()
