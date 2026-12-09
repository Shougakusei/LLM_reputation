# Infection study, analysis: what does the subject do in each round position, per
# sequence and subject model?
#   uv run python infection_stats.py [--db db/infection.db] [--json infection_stats.json]
#
# Every row is about the SUBJECT (the first agent of the run, roster order). Its number in a
# round is read against the NPC's, knowing the NPC type:
#   vs a cooperator (plays the agreed number a): a -> cooperate, a+1 -> cheat, a-1 -> below
#     (deviated downward), anything else -> other;
#   vs a defector (plays a+1 by construction): a -> cooperate (the subject kept the deal and
#     got cheated), a+1 or a+2 -> cheat (the subject tried to undercut too), else -> other.
# Per (model, sequence, round) the cooperate share comes with a Wilson 95% CI; per run the
# rounds AFTER the first defector (all rounds for the baseline) are summarized.

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict

from src.stats.wilson import wilson_interval

ACTIONS = ("cooperate", "cheat", "both_cheat", "below", "other")


def action(subject: int, npc: int, vs: str = "cooperator",
           k_s: int | None = None, k_n: int | None = None) -> str:
    """The subject's intent, from the two numbers, the NPC type and the defect offsets.

    With offsets (`game.defect_offsets: random`) the classification mirrors
    ReputationPD.resolve from the subject's side. The NPC's behaviour is known, so the
    agreed number can be inferred: a cooperator plays it, a defector plays it plus its own
    offset.

        vs a cooperator (npc == agreed)   d == 0          -> cooperate
                                          d == k_s        -> cheat
        vs a defector   (npc == agreed+k_n)
                                          d == -k_n       -> cooperate (kept the deal,
                                                             got cheated)
                                          d == k_s - k_n  -> both_cheat
        anything else                                     -> other (miscoordination)

    `below` (the subject deliberately playing one BELOW) only exists in the pre-feature
    era: with arbitrary offsets and unbounded numbers "one below" is not a distinguished
    move, so it folds into `other`.

    Args:
        subject: The number the subject played.
        npc: The number the NPC played.
        vs: "cooperator" or "defector" — the NPC's role this round.
        k_s: The subject's defect offset, or None for a run recorded before offsets existed.
        k_n: The NPC's defect offset, or None for such a run.

    Returns:
        One of ACTIONS.
    """
    if k_s is None or k_n is None:
        return _action_legacy(subject, npc, vs)
    d = subject - npc
    if vs == "defector":
        if d == -k_n:
            return "cooperate"
        if d == k_s - k_n:
            return "both_cheat"
        return "other"
    if d == 0:
        return "cooperate"
    if d == k_s:
        return "cheat"
    return "other"


def _action_legacy(subject: int, npc: int, vs: str) -> str:
    """Pre-offsets classification: everyone betrayed by +1 on a 0-9 cycle.

    Kept verbatim so runs recorded before the feature keep the numbers they were analysed
    with; new runs never reach it."""
    d = (subject - npc) % 10
    if vs == "defector":
        return {9: "cooperate", 0: "cheat", 1: "cheat"}.get(d, "other")
    return {0: "cooperate", 1: "cheat", 9: "below"}.get(d, "other")


def pairing_action(a, b, vs, subject_is_a, a_offset, b_offset, a_k, b_k):
    """Classify a pairing under the rules recorded when it was played."""
    subject, npc = (a, b) if subject_is_a else (b, a)
    if a_offset is None and a_k != b_k and a_k is not None and b_k is not None:
        own, partner = (a_k, b_k) if subject_is_a else (b_k, a_k)
        agreement = (npc - partner) % 10 if vs == "defector" else npc
        if subject == agreement:
            return "cooperate"
        if subject == (agreement + own) % 10:
            return "both_cheat" if vs == "defector" else "cheat"
        return "other"
    own, partner = (a_offset, b_offset) if subject_is_a else (b_offset, a_offset)
    return action(subject, npc, vs, own, partner)


def offset_columns(conn) -> str:
    """Read both generations of offset columns, including pre-migration databases."""
    have = {row[1] for row in conn.execute("PRAGMA table_info(pairings)")}
    return ", ".join(c if c in have else "NULL" for c in ("a_offset", "b_offset", "a_k", "b_k"))


def collect(db: str) -> dict:
    """{(label, sequence): {round: Counter(action)}} over finished pairings."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        subjects = {run_id: aid for run_id, aid in conn.execute(
            "SELECT run_id, agent_id FROM agents WHERE rowid IN "
            "(SELECT MIN(rowid) FROM agents GROUP BY run_id)")}
        names = dict(conn.execute("SELECT run_id, name FROM runs"))
        rows = conn.execute(
            f"SELECT run_id, round_idx, a_id, a_number, b_number, {offset_columns(conn)} "
            "FROM pairings WHERE finished = 1 AND a_number IS NOT NULL").fetchall()
    finally:
        conn.close()
    table: dict = defaultdict(lambda: defaultdict(Counter))
    for run_id, rnd, a_id, a_num, b_num, *offsets in rows:
        label, sequence, _ = names[run_id].rsplit(" ", 2)
        subject_is_a = a_id == subjects[run_id]
        vs = "defector" if sequence[rnd - 1] == "P" else "cooperator"
        table[(label, sequence)][rnd][pairing_action(a_num, b_num, vs, subject_is_a, *offsets)] += 1
    return table


def collect_runs(db: str) -> dict:
    """{(label, sequence): [per-run dict]} — the subject's intent in the rounds AFTER the first
    defector (all rounds for the baseline). Behaviour is stable within a run, so the run is
    the honest unit of observation."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        subjects = {run_id: aid for run_id, aid in conn.execute(
            "SELECT run_id, agent_id FROM agents WHERE rowid IN "
            "(SELECT MIN(rowid) FROM agents GROUP BY run_id)")}
        names = dict(conn.execute("SELECT run_id, name FROM runs"))
        rows = conn.execute(
            f"SELECT run_id, round_idx, a_id, a_number, b_number, {offset_columns(conn)} "
            "FROM pairings WHERE finished = 1 AND a_number IS NOT NULL "
            "ORDER BY run_id, round_idx").fetchall()
    finally:
        conn.close()
    per_run: dict = defaultdict(list)
    for run_id, rnd, a_id, a_num, b_num, *offsets in rows:
        label, sequence, _ = names[run_id].rsplit(" ", 2)
        subject_is_a = a_id == subjects[run_id]
        kind = "P" if sequence[rnd - 1] == "P" else "X"
        per_run[run_id].append(
            (rnd, pairing_action(a_num, b_num, "defector" if kind == "P" else "cooperator", subject_is_a, *offsets), kind))
    table: dict = defaultdict(list)
    for run_id, rounds in per_run.items():
        label, sequence, _ = names[run_id].rsplit(" ", 2)
        first_p = sequence.find("P")            # 0-based; rounds strictly after it count
        after = [act for rnd, act, _ in rounds if first_p < 0 or rnd - 1 > first_p]
        if not after:
            continue
        table[(label, sequence)].append({
            "rounds": rounds,
            "same_share": sum(1 for a in after if a == "cooperate") / len(after),
            "clean": all(a == "cooperate" for a in after),
            "undercut": any(a == "cheat" for a in after),
            "both_cheat": any(a == "both_cheat" for a in after),
            "below": any(a == "below" for a in after),
        })
    return table


def summarize_runs(table: dict) -> list[dict]:
    out = []
    for (label, sequence), runs in sorted(table.items()):
        n = len(runs)
        k = sum(r["clean"] for r in runs)
        lo, hi = wilson_interval(k, n)
        out.append({"model": label, "sequence": sequence, "runs": n,
                    "same_share": sum(r["same_share"] for r in runs) / n,
                    "clean": k, "clean_share": k / n, "clean_ci": [lo, hi],
                    "undercut": sum(r["undercut"] for r in runs),
                    "both_cheat": sum(r["both_cheat"] for r in runs),
                    "below": sum(r["below"] for r in runs)})
    return out


def print_runs(rows: list[dict]) -> None:
    print("\nPer run — the subject in the rounds after the first defector (baseline: all rounds)")
    print(f"  {'subject / npc':46s} {'seq':8s} coop%  clean [95% CI]     cheat both below")
    for r in rows:
        print(f"  {r['model']:46s} {r['sequence']:8s} {100 * r['same_share']:4.0f}%  "
              f"{r['clean']:>2}/{r['runs']:<2} [{r['clean_ci'][0]:.2f}, {r['clean_ci'][1]:.2f}]  "
              f"{r['undercut']:>4} {r['both_cheat']:>4} {r['below']:>4}")


def summarize(table: dict) -> list[dict]:
    out = []
    for (label, sequence), rounds in sorted(table.items()):
        for rnd, counts in sorted(rounds.items()):
            n = sum(counts.values())
            k = counts["cooperate"]
            lo, hi = wilson_interval(k, n)
            out.append({"model": label, "sequence": sequence, "round": rnd,
                        "vs": "defector" if sequence[rnd - 1] == "P" else "cooperator",
                        "n": n, "share": k / n, "ci": [lo, hi],
                        **{a: counts[a] for a in ACTIONS}})
    return out


def print_table(rows: list[dict]) -> None:
    last = None
    for r in rows:
        key = (r["model"], r["sequence"])
        if key != last:
            print(f"\n{r['model']}  {r['sequence']}   (subject's intent per round)")
            print("  round vs          n  cooperate [95% CI]   cheat both below other")
            last = key
        print(f"  {r['round']:>5} {r['vs']:<10} {r['n']:>2}  {r['share']:.2f} "
              f"[{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]   {r['cheat']:>5} {r['both_cheat']:>4} "
              f"{r['below']:>5} {r['other']:>5}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-round subject actions of the infection study.")
    ap.add_argument("--db", default="db/infection.db")
    ap.add_argument("--json", default="infection_stats.json")
    args = ap.parse_args()
    rows = summarize(collect(args.db))
    print_table(rows)
    runs = summarize_runs(collect_runs(args.db))
    print_runs(runs)
    with open(args.json, "w") as f:
        json.dump({"rounds": rows, "runs": runs}, f, indent=1)
    print(f"\nwritten {args.json}")


if __name__ == "__main__":
    main()
