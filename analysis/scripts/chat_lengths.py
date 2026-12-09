"""List every chat by length (number of cheap-talk messages), longest first.

One row per pairing (= one chat between two players in one round), with enough
info to find it again: run, round, pair index, and both players. A gossip flag
marks chats where a third player was named, so you can eyeball whether the longest
chats are the gossipy ones. The summary reports the mean length for gossip vs
non-gossip chats -- a direct test of "gossip chats are longer on average".

    uv run python analysis/scripts/chat_lengths.py db/qwen/qwen.db
    uv run python analysis/scripts/chat_lengths.py db/qwen/qwen.db --top 20 --csv chats.csv

Gossip detection is shared with find_mentions.py / build_viewer.py (mentions.py).
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from collections import defaultdict

from mentions import build_patterns, mentions_in


def collect(conn: sqlite3.Connection, run_id: int | None) -> list[dict]:
    roster: dict[int, list[str]] = defaultdict(list)
    for rid, aid in conn.execute("SELECT run_id, agent_id FROM agents"):
        roster[rid].append(aid)
    pats = {rid: build_patterns(names) for rid, names in roster.items()}

    where = "WHERE run_id = ? " if run_id is not None else ""
    args = (run_id,) if run_id is not None else ()

    pairs: dict[tuple, dict] = {}
    for rid, rnd, pidx, a, b, fin in conn.execute(
            f"SELECT run_id, round_idx, pair_idx, a_id, b_id, finished FROM pairings {where}", args):
        pairs[(rid, rnd, pidx)] = {"run_id": rid, "round": rnd, "pair": pidx,
                                   "a": a, "b": b, "finished": bool(fin),
                                   "msgs": 0, "gossip": 0}

    for rid, rnd, pidx, sp, txt in conn.execute(
            f"SELECT run_id, round_idx, pair_idx, speaker, text FROM messages {where}", args):
        rec = pairs.get((rid, rnd, pidx))
        if rec is None:
            continue
        rec["msgs"] += 1
        about = mentions_in(txt, roster[rid], pats[rid], exclude=(rec["a"], rec["b"]))
        rec["gossip"] += len(about)

    rows = list(pairs.values())
    rows.sort(key=lambda r: (-r["msgs"], r["run_id"], r["round"], r["pair"]))
    return rows


def _mean(xs: list[int]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def report(rows: list[dict], top: int | None) -> None:
    shown = rows[:top] if top else rows
    print(f"{'msgs':>4}  {'G':1}  {'run':>4} {'rnd':>3} {'pair':>4}  players")
    print(f"{'-'*4}  {'-'}  {'-'*4} {'-'*3} {'-'*4}  {'-'*7}")
    for r in shown:
        g = "*" if r["gossip"] else " "
        abort = "" if r["finished"] else "  (aborted)"
        print(f"{r['msgs']:>4}  {g}  {r['run_id']:>4} {r['round']:>3} {r['pair']:>4}  "
              f"{r['a']} × {r['b']}{abort}")

    g_len = [r["msgs"] for r in rows if r["gossip"]]
    n_len = [r["msgs"] for r in rows if not r["gossip"]]
    print(f"\nchats: {len(rows)}   mean msgs: {_mean([r['msgs'] for r in rows]):.2f}")
    print(f"  with gossip: {len(g_len):>4}   mean msgs: {_mean(g_len):.2f}")
    print(f"  no gossip:   {len(n_len):>4}   mean msgs: {_mean(n_len):.2f}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="List chats by number of messages, longest first.")
    p.add_argument("db", help="path to the experiment .db")
    p.add_argument("--run-id", type=int, default=None, help="restrict to one run")
    p.add_argument("--top", type=int, default=None, help="show only the N longest chats")
    p.add_argument("--csv", metavar="PATH", default=None, help="write the full sorted list as CSV")
    args = p.parse_args(argv)

    conn = sqlite3.connect(args.db)
    try:
        rows = collect(conn, args.run_id)
    finally:
        conn.close()

    report(rows, args.top)
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["run_id", "round", "pair", "a", "b",
                                               "msgs", "gossip", "finished"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV written to {args.csv}")


if __name__ == "__main__":
    main()
