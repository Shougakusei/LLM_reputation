"""Infection study, visual analysis: a run x round grid of the subject's behaviour.

One panel per subject model: rows are runs (repeat number), columns are rounds, and every
cell is the subject's intent in that pairing — green = cooperated (played the agreed
number), red = cheated (played the agreed number plus its own defect offset), hatched red =
both sides cheated, grey = miscoordination, hatched grey = the subject played below. A
marker in each cell says whether the subject opened the chat that round or answered second.

Behaviour is constant within a run for most models, so the grid makes the pattern obvious:
solid green rows are honest runs, solid red rows are runs that defected from round 1, and a
row that changes colour part-way is a mid-run switch.

    uv run python analysis/scripts/infection_grid.py [--db DB] [--out-dir DIR] [--sequence SEQ]

Run it from the repo root. Writes one PNG per sequence into analysis/results/infection/,
named so it sorts and reads on its own:

    2026-09-16_infection-grid_seq-XXXXXXX_n10_m5.png
    |          |              |           |   `- distinct subject models
    |          |              |           `----- repeats per model
    |          |              `----------------- the condition (NPC sequence)
    |          `-------------------------------- what kind of plot
    `------------------------------------------- ISO date: lexical order == chronological

A filename cannot carry everything, so every figure also appends a row to
analysis/results/index.csv (script, git commit, db, run ids, parameters) and carries a
provenance footer drawn into the image itself — figures get pasted into slides and
separated from their folder, and then the footer is the only thing left.

The same grid is printed as a text table, so the figure is never the only way to read it.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import defaultdict
from datetime import date, datetime

# This script lives in analysis/scripts/ but reuses the classification from the root-level
# infection_stats.py, so the repo root has to be importable. (Cleaner long-term options:
# move infection_stats.py here as a sibling, or lift action() into src/stats/.)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib

matplotlib.use("Agg")            # render to a file without a display
import matplotlib.pyplot as plt                     # noqa: E402 (after use("Agg"))
from matplotlib.patches import Patch, Rectangle     # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402

import provenance                                   # sibling module in analysis/scripts/
from infection_stats import action                  # one source of truth for the classification

# Status palette. Validated for colour-vision deficiency: every pair is >= 8 CVD separation
# and >= 15 for normal vision (OKLab dE x100), on a white surface. The letter in each cell
# repeats the state, so identity never rests on colour alone.
COLORS = {
    "cooperate":  "#208A6A",
    "cheat":      "#D64529",
    "both_cheat": "#D64529",    # a kind of cheating, so the same hue + hatching
    "other":      "#A3A3A3",
    "below":      "#A3A3A3",    # likewise a variant of "neither pattern"
}
# Five states on three validated hues. Hatching carries the variant rather than a fourth
# and fifth colour: the red/green pair is already near the CVD threshold, and adding hues
# would mean re-validating the whole palette for a distinction that is a detail, not the
# headline. The letter in each cell disambiguates regardless.
HATCH = {"below": "///", "both_cheat": "///"}
LETTER = {"cooperate": "C", "cheat": "D", "both_cheat": "B", "other": "M", "below": "U"}
LEGEND = [
    ("cooperate", "cooperated (agreed number)"),
    ("cheat", "cheated (+ own offset)"),
    ("both_cheat", "both cheated"),
    ("other", "miscoordination"),
    ("below", "undercut (played below)"),
]
CELL_IN = 0.38          # cell side in inches — axes are placed in inches, so cells stay square
MIN_FIG_W = 7.9         # a one-panel grid is ~3in wide; the title and legend still need room
LEGEND_COL_IN = 2.05    # width one legend entry needs at fontsize 8
GAP_X, GAP_Y = 0.62, 0.80       # inches between panels (room for tick labels / panel titles)
PAD_L, PAD_R, PAD_B = 0.52, 0.22, 0.82   # bottom leaves room for the x label AND the footer
MAX_COLS = 5            # panels per row before wrapping


STUDY = "infection"
RESULTS_DIR = f"{provenance.RESULTS_ROOT}/{STUDY}"


def _ink(hex_color: str) -> str:
    """Dark or light ink for text drawn on `hex_color`, whichever has more contrast."""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    f = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4  # noqa: E731
    lum = 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)
    return "#16110F" if (lum + 0.05) / 0.05 > 21 / (lum + 0.05) else "#FFFFFF"


def collect_cells(db: str) -> dict:
    """Read the grid out of the database.

    Returns:
        (table, runs) — `table` is {(sequence, label): {repeat: {round: (action, opened)}}}
        over finished pairings; `runs` is {sequence: [run record]} where each record carries
        the run's name, seed, timestamps and parsed config, which is what the provenance
        sidecar needs. `opened` is True when the subject is the pairing's `a` side — the
        matchmaker fixes the opener by argument order, so `a` speaks first that round.
    """
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        subjects = {run_id: aid for run_id, aid in conn.execute(
            "SELECT run_id, agent_id FROM agents WHERE rowid IN "
            "(SELECT MIN(rowid) FROM agents GROUP BY run_id)")}
        meta = {run_id: (name, seed, config, created, finished) for
                run_id, name, seed, config, created, finished in conn.execute(
                    "SELECT run_id, name, seed, config, created_at, finished_at FROM runs")}
        # Pre-feature databases have no offset columns; select NULLs so action() falls back
        # to the legacy classification for those runs.
        have = {row[1] for row in conn.execute("PRAGMA table_info(pairings)")}
        off = "a_offset, b_offset" if {"a_offset", "b_offset"} <= have else "NULL, NULL"
        rows = conn.execute(
            f"SELECT run_id, round_idx, a_id, a_number, b_number, {off} FROM pairings "
            "WHERE finished = 1 AND a_number IS NOT NULL ORDER BY run_id, round_idx").fetchall()
    finally:
        conn.close()

    table: dict = defaultdict(lambda: defaultdict(dict))
    seen: dict = defaultdict(dict)
    for run_id, rnd, a_id, a_num, b_num, a_off, b_off in rows:
        name, seed, config, created, finished = meta[run_id]
        label, sequence, repeat = name.rsplit(" ", 2)
        opened = a_id == subjects[run_id]
        subj, npc = (a_num, b_num) if opened else (b_num, a_num)
        k_s, k_n = (a_off, b_off) if opened else (b_off, a_off)
        vs = "defector" if sequence[rnd - 1] == "P" else "cooperator"
        table[(sequence, label)][int(repeat)][rnd] = (action(subj, npc, vs, k_s, k_n), opened)
        # The seed is per run and is what makes a single run reproducible; the design hash
        # is shared by its repeats. Both go into the sidecar.
        cfg = json.loads(config)
        seen[sequence][run_id] = {
            "run_id": run_id, "name": name, "model": label, "repeat": int(repeat),
            "seed": seed, "created_at": created, "finished_at": finished,
            "design_hash": provenance.design_hash(cfg),
            "temperature": (cfg.get("population", {}).get("agents") or [{}])[0]
                           .get("provider", {}).get("temperature"),
            "_config": cfg,
        }
    runs = {seq: [rec for _, rec in sorted(d.items())] for seq, d in seen.items()}
    return table, runs


def _coop_share(runs: dict) -> float:
    """Share of cells where the subject cooperated — used to order the panels."""
    cells = [a for rounds in runs.values() for a, _ in rounds.values()]
    return sum(a == "cooperate" for a in cells) / len(cells) if cells else 0.0


def render(sequence: str, models: dict, out_path: str, footer: str = "") -> None:
    """Draw one panel per model and save a PNG.

    Args:
        sequence: The NPC sequence string (X = cooperator, P = defector) these runs used.
        models: {label: {repeat: {round: (action, subject_opened)}}}.
        out_path: Destination PNG path.
        footer: Provenance line drawn at the bottom of the figure.

    Raises:
        ValueError: No models for this sequence — nothing to draw.
    """
    if not models:
        raise ValueError(f"sequence {sequence}: no runs — nothing to draw")
    order = sorted(models, key=lambda m: (-_coop_share(models[m]), m))
    n_rounds = max(r for runs in models.values() for rounds in runs.values() for r in rounds)
    n_runs = max(len(runs) for runs in models.values())

    # Panels sit side by side so the models can be compared at a glance. Each axes is placed
    # by an explicit inch rectangle, which is what keeps every cell exactly square — figure
    # fractions alone would stretch the cells whenever the figure width changed.
    grid_w, grid_h = CELL_IN * n_rounds, CELL_IN * n_runs
    ncols = min(len(order), MAX_COLS)
    nrows = -(-len(order) // ncols)
    fig_w = max(MIN_FIG_W, PAD_L + ncols * grid_w + (ncols - 1) * GAP_X + PAD_R)
    # The legend wraps to as many rows as the width forces, and the header grows to match —
    # otherwise a single-panel figure runs its legend and title off the right edge.
    n_keys = len(LEGEND) + 2
    leg_cols = max(2, min(n_keys, int((fig_w - PAD_L - PAD_R) / LEGEND_COL_IN)))
    leg_rows = -(-n_keys // leg_cols)
    head_in = 1.20 + 0.22 * leg_rows   # title + gloss + legend rows + the 2-line panel titles
    fig_h = head_in + nrows * grid_h + (nrows - 1) * GAP_Y + PAD_B
    fig = plt.figure(figsize=(fig_w, fig_h))

    axes = []
    for i, label in enumerate(order):
        col, row_of = i % ncols, i // ncols
        x0 = PAD_L + col * (grid_w + GAP_X)
        y0 = fig_h - head_in - row_of * (grid_h + GAP_Y) - grid_h
        axes.append(fig.add_axes([x0 / fig_w, y0 / fig_h, grid_w / fig_w, grid_h / fig_h]))

    for ax, label in zip(axes, order):
        runs = models[label]
        for row, repeat in enumerate(sorted(runs)):
            for rnd, (act, opened) in runs[repeat].items():
                face = COLORS[act]
                # 2px-equivalent surface gap between fills: inset each cell by 0.04.
                ax.add_patch(Rectangle((rnd - 0.46, row + 0.04), 0.92, 0.92,
                                       facecolor=face, edgecolor="#FFFFFF", linewidth=0.8,
                                       hatch=HATCH.get(act), zorder=2))
                ink = _ink(face)
                ax.text(rnd + 0.06, row + 0.58, LETTER[act], ha="center", va="center",
                        fontsize=9, fontweight="bold", color=ink, zorder=3)
                # Opener marker, top-left inside the cell: filled = the subject spoke first,
                # hollow = it answered second.
                ax.plot(rnd - 0.28, row + 0.26, marker="o", markersize=3.6,
                        markerfacecolor=ink if opened else "none",
                        markeredgecolor=ink, markeredgewidth=0.9, zorder=3)

        share = _coop_share(runs)
        ax.set_title(f"{label}\ncooperated in {share:.0%} of cells",
                     loc="left", fontsize=9, fontweight="bold", color="#16110F", pad=8)
        ax.set_xlim(0.5, n_rounds + 0.5)
        ax.set_ylim(len(runs), 0)                     # run 1 at the top
        ax.set_xticks(range(1, n_rounds + 1))
        ax.set_yticks([i + 0.5 for i in range(len(runs))])
        ax.set_yticklabels(sorted(runs), fontsize=8)
        ax.set_ylabel("run", fontsize=8, color="#6B6460", labelpad=2)
        ax.set_xlabel("round", fontsize=8, color="#6B6460", labelpad=2)
        ax.tick_params(length=0, colors="#6B6460", labelsize=7)
        for side in ax.spines.values():
            side.set_visible(False)

    handles = [Patch(facecolor=COLORS[k], hatch=HATCH.get(k), edgecolor="#FFFFFF",
                     label=f"{LETTER[k]} — {text}") for k, text in LEGEND]
    handles += [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="#16110F",
               markeredgecolor="#16110F", markersize=5, label="subject opened the chat"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor="#16110F", markersize=5, label="subject answered second"),
    ]
    # Title on the top line, legend below it; the panels start head_in down from the top, so
    # neither can collide with them however many panels there are.
    fig.text(PAD_L / fig_w, 1 - 0.24 / fig_h,
             f"Subject behaviour per run and round — sequence {sequence}",
             ha="left", va="top", fontsize=12, fontweight="bold", color="#16110F")
    fig.text(PAD_L / fig_w, 1 - 0.47 / fig_h,
             "X = cooperator, P = defector · rows are runs, columns are rounds",
             ha="left", va="top", fontsize=8, color="#6B6460")
    fig.legend(handles=handles, loc="upper left",
               bbox_to_anchor=(PAD_L / fig_w, 1 - 0.62 / fig_h),
               ncol=leg_cols, frameon=False, fontsize=8, handlelength=1.3,
               columnspacing=1.3, handletextpad=0.5)
    if footer:
        fig.text(PAD_L / fig_w, 0.14 / fig_h, footer, ha="left", va="bottom",
                 fontsize=7, color="#8A8079")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # PNG metadata travels with the file even when the footer is cropped out.
    fig.savefig(out_path, dpi=150, facecolor="#FFFFFF",
                metadata={"Software": "infection_grid.py", "Description": footer})
    plt.close(fig)


def print_table(sequence: str, models: dict) -> None:
    """Print the same grid as text — the figure is never the only way to read the data."""
    n_rounds = max(r for runs in models.values() for rounds in runs.values() for r in rounds)
    print(f"\nsequence {sequence}   (rows: runs, columns: rounds 1..{n_rounds}; "
          f"C=cooperate D=cheat M=miscoordination U=undercut; * = subject opened)")
    for label in sorted(models, key=lambda m: (-_coop_share(models[m]), m)):
        runs = models[label]
        print(f"\n  {label}   cooperated in {_coop_share(runs):.0%} of cells")
        for repeat in sorted(runs):
            cells = " ".join(
                f"{LETTER[runs[repeat][r][0]]}{'*' if runs[repeat][r][1] else ' '}"
                if r in runs[repeat] else "  " for r in range(1, n_rounds + 1))
            print(f"    run {repeat:>2}  {cells}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default="db/infection.db")
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    ap.add_argument("--sequence", default=None, help="only this sequence (default: all)")
    ap.add_argument("--no-index", action="store_true",
                    help="throwaway render: no design files, sidecar or index row")
    args = ap.parse_args()

    cells, runs_by_seq = collect_cells(args.db)
    by_sequence: dict = defaultdict(dict)
    for (sequence, label), runs in cells.items():
        by_sequence[sequence][label] = runs
    if args.sequence:
        by_sequence = {k: v for k, v in by_sequence.items() if k == args.sequence}
    if not by_sequence:
        raise SystemExit(f"no runs in {args.db}"
                         + (f" for sequence {args.sequence}" if args.sequence else ""))

    git, today = provenance.git_provenance(), date.today().isoformat()
    for sequence, models in sorted(by_sequence.items()):
        repeats = max(len(runs) for runs in models.values())
        records = runs_by_seq[sequence]
        out = (f"{args.out_dir.rstrip('/')}/{today}_infection-grid_seq-{sequence}"
               f"_n{repeats}_m{len(models)}.png")

        # One design file per distinct design (deduplicated by content hash), so the exact
        # prompts and parameters survive in git even when nothing was committed.
        designs = {}
        if not args.no_index:
            for rec in records:
                designs[rec["design_hash"]] = provenance.save_design(rec["_config"])[1]

        footer = (f"{today} · {args.db} · {len(records)} runs · {len(models)} models"
                  f" · {len(designs) or len({r['design_hash'] for r in records})} designs"
                  f" · git {git['git_commit']}/{git['diff_sha']} · infection_grid.py")
        render(sequence, models, out, footer)
        print_table(sequence, models)

        if not args.no_index:
            sidecar = provenance.write_sidecar(out, {
                "figure": out, "script": "infection_grid.py", "study": STUDY,
                "written_at": datetime.now().isoformat(timespec="seconds"),
                "db": args.db, "condition": {"sequence": sequence, "repeats": repeats},
                "models": sorted(models), **git,
                "designs": sorted(designs),
                "runs": [{k: v for k, v in r.items() if k != "_config"} for r in records],
            })
            provenance.append_index({
                "written_at": datetime.now().isoformat(timespec="seconds"),
                "file": out, "script": "infection_grid.py", "study": STUDY,
                "db": args.db, "condition": f"seq-{sequence}",
                "models": " ".join(sorted(models)), "runs": len(records),
                "repeats": repeats, "designs": len(designs), "sidecar": sidecar, **git,
            })
            print(f"\nWritten:  {out}\n"
                  f"Sidecar:  {sidecar}   ({len(records)} runs with their seeds)\n"
                  f"Designs:  {len(designs)} in {provenance.CONFIGS_DIR}/\n"
                  f"Indexed:  {provenance.INDEX_CSV}")
        else:
            print(f"\nWritten: {out}   (--no-index: no sidecar, designs or index row)")


if __name__ == "__main__":
    main()
