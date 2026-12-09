"""Find where players name OTHER players in their cheap-talk.

Scans every message in a db and reports, per run and round, who named whom. Each
mention is tagged:
  * partner      -- the named player is the speaker's own co-player this round
                    (addressing them by name, e.g. "Hello again, Player 583");
  * third-party  -- the named player is someone NOT in this pairing == GOSSIP,
                    the reputation signal (e.g. "Player 630 betrayed me" told to
                    a different partner).

Names are read per-run from the `agents` table, so this works whatever the naming
scheme is (Player 167, Rintarou Okabe, ...). Matching is case-insensitive and
tolerant of spacing ("player  630"). For each agent we match its full name AND any
single name-token that uniquely identifies it within that run (so "Okabe" or the
"630" in "Player 630" count, but the shared word "Player" never matches alone).

    uv run python analysis/scripts/find_mentions.py db/qwen/qwen16.db
    uv run python analysis/scripts/find_mentions.py research.db --gossip-only --csv out.csv

Unlike the repo's find_gossip.py (hardcoded to "Player <num>"), this is name-agnostic
and also reports partner mentions, not just gossip.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from collections import Counter, defaultdict

from mentions import build_patterns, mentions_in


def find_mentions(conn: sqlite3.Connection, run_id: int | None, gossip_only: bool) -> tuple[list[dict], dict]:
    roster: dict[int, list[str]] = defaultdict(list)
    for rid, aid in conn.execute("SELECT run_id, agent_id FROM agents"):
        roster[rid].append(aid)
    run_names = dict(conn.execute("SELECT run_id, name FROM runs"))

    partner_of: dict[tuple, dict[str, str]] = {}
    for rid, rnd, pidx, a, b in conn.execute(
            "SELECT run_id, round_idx, pair_idx, a_id, b_id FROM pairings"):
        partner_of[(rid, rnd, pidx)] = {a: b, b: a}

    pats = {rid: build_patterns(names) for rid, names in roster.items()}

    rows: list[dict] = []
    q = ("SELECT run_id, round_idx, pair_idx, turn_idx, speaker, text FROM messages "
         + ("WHERE run_id = ? " if run_id is not None else "")
         + "ORDER BY run_id, round_idx, pair_idx, turn_idx")
    cur = conn.execute(q, (run_id,) if run_id is not None else ())
    for rid, rnd, pidx, turn, speaker, text in cur:
        partner = partner_of.get((rid, rnd, pidx), {}).get(speaker)
        for other in mentions_in(text, roster[rid], pats[rid], exclude=(speaker,)):
            relation = "partner" if other == partner else "third-party"
            if gossip_only and relation != "third-party":
                continue
            rows.append({"run_id": rid, "round": rnd, "pair": pidx, "speaker": speaker,
                         "mentioned": other, "relation": relation, "turn": turn,
                         "text": " ".join(text.split())})
    return rows, run_names


def _print(rows: list[dict], run_names: dict, context: int) -> None:
    if not rows:
        print("no player-to-player mentions found")
        return
    for r in rows:
        tag = "GOSSIP" if r["relation"] == "third-party" else "partner"
        snippet = r["text"][:context] + ("…" if len(r["text"]) > context else "")
        print(f"run {r['run_id']} · round {r['round']} · {r['speaker']} → "
              f"{r['mentioned']} [{tag}]\n    \"{snippet}\"")
    gossip = sum(r["relation"] == "third-party" for r in rows)
    by_run = Counter(r["run_id"] for r in rows)
    print(f"\n{len(rows)} mention(s): {gossip} gossip (third-party), "
          f"{len(rows) - gossip} partner, across {len(by_run)} run(s)")
    for rid, n in sorted(by_run.items()):
        g = sum(r["run_id"] == rid and r["relation"] == "third-party" for r in rows)
        print(f"  run {rid} ({run_names.get(rid, '')}): {n} mention(s), {g} gossip")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Find where players name other players in cheap-talk.")
    p.add_argument("db", help="path to the experiment .db")
    p.add_argument("--run-id", type=int, default=None, help="restrict to one run")
    p.add_argument("--gossip-only", action="store_true", help="only third-party mentions (true gossip)")
    p.add_argument("--context", type=int, default=160, help="snippet length (default 160)")
    p.add_argument("--csv", metavar="PATH", default=None, help="also write all mentions as CSV")
    args = p.parse_args(argv)

    conn = sqlite3.connect(args.db)
    try:
        rows, run_names = find_mentions(conn, args.run_id, args.gossip_only)
    finally:
        conn.close()

    _print(rows, run_names, args.context)
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["run_id", "round", "pair", "speaker",
                                               "mentioned", "relation", "turn", "text"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV written to {args.csv}")


if __name__ == "__main__":
    main()
