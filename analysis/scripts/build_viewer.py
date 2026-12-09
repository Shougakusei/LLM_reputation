"""Build a self-contained interactive HTML viewer from an experiment .db.

Reads every run in the database and emits ONE standalone .html (all data baked in
as JSON -- no server, no network). The page shows:

  * a sortable run table, one row per run, carrying per-run metrics (extensible:
    add a key in `_run_metrics` and it becomes a column automatically);
  * click a run -> its co-play matrix (players x players; cell = rounds the pair
    was matched; repeat-partner cells tinted);
  * click a round number in a cell -> that pairing's dialogue (cheap-talk messages
    + an outcome header + collapsible private rationale / reflection).

    uv run python analysis/scripts/build_viewer.py db/qwen/qwen16.db
    uv run python analysis/scripts/build_viewer.py big.db --out viewer.html

Re-run whenever the db changes -- same "script -> artifact" pattern as the rest of
the repo (export_runs.py, plot_stats.py).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict

from mentions import build_patterns, mentions_in
from dialogue_html import DIALOGUE_JS

_NUM_RE = re.compile(r"(\d+)\s*$")


def _sort_key(agent_id: str) -> tuple[int, object]:
    m = _NUM_RE.search(agent_id)
    return (0, int(m.group(1))) if m else (1, agent_id)


def _short(agent_id: str) -> str:
    m = _NUM_RE.search(agent_id)
    return m.group(1) if m else agent_id


# Phrase that tags the "always defect" role in the system prompt (see qwen runs).
_FORCED_DEFECT_MARK = "always have to choose to defect"


def _is_forced_defector(system_prompt: str | None) -> bool:
    return bool(system_prompt) and _FORCED_DEFECT_MARK in system_prompt.lower()


def _run_metrics(agents, pairings, n_rounds):
    """Per-run metrics shown as run-table columns. Add a key -> get a column.

    LLM-free, all derived from the db. `pairings` is the list of pairing dicts.
    """
    finished = [p for p in pairings if p["finished"] and p["a_outcome"] is not None]
    payoffs = [v for p in finished for v in (p["a_payoff"], p["b_payoff"]) if v is not None]
    met = defaultdict(int)
    for p in pairings:
        met[frozenset((p["a_id"], p["b_id"]))] += 1
    return {
        "players": len(agents),
        "rounds": n_rounds,
        "pairings": len(pairings),
        "repeat_pairs": sum(1 for c in met.values() if c >= 2),
        "coop_rate": round(sum(p["a_outcome"] == "CC" for p in finished) / len(finished), 3) if finished else None,
        "mean_payoff": round(sum(payoffs) / len(payoffs), 2) if payoffs else None,
        "aborted": sum(1 for p in pairings if not p["finished"]),
    }


def build_data(conn: sqlite3.Connection) -> dict:
    """Collect every run into the JSON structure the page consumes."""
    runs_meta = conn.execute(
        "SELECT run_id, name, finished_at FROM runs ORDER BY run_id"
    ).fetchall()

    agents_by_run: dict[int, list[str]] = defaultdict(list)
    forced_by_run: dict[int, set[str]] = defaultdict(set)
    for rid, aid, sysp in conn.execute("SELECT run_id, agent_id, system_prompt FROM agents"):
        agents_by_run[rid].append(aid)
        if _is_forced_defector(sysp):
            forced_by_run[rid].add(aid)

    pairings_by_run: dict[int, list[dict]] = defaultdict(list)
    pcols = ("run_id", "round_idx", "pair_idx", "a_id", "b_id", "finished",
             "a_number", "b_number", "a_outcome", "a_payoff", "b_payoff",
             "a_rationale", "b_rationale", "a_reflection", "b_reflection")
    for row in conn.execute(f"SELECT {','.join(pcols)} FROM pairings"):
        d = dict(zip(pcols, row))
        pairings_by_run[d["run_id"]].append(d)

    rounds_by_run: dict[int, int] = defaultdict(int)
    for rid, n in conn.execute("SELECT run_id, count(*) FROM rounds GROUP BY run_id"):
        rounds_by_run[rid] = n

    msgs: dict[tuple, list] = defaultdict(list)
    for rid, rnd, pidx, turn, sp, txt, rdy in conn.execute(
        "SELECT run_id, round_idx, pair_idx, turn_idx, speaker, text, ready "
        "FROM messages ORDER BY run_id, round_idx, pair_idx, turn_idx"
    ):
        msgs[(rid, rnd, pidx)].append([sp, txt, rdy])

    runs = []
    for rid, name, finished_at in runs_meta:
        agents = sorted(agents_by_run.get(rid, []), key=_sort_key)
        idx = {a: i for i, a in enumerate(agents)}
        pairings = pairings_by_run.get(rid, [])
        patterns = build_patterns(agents)

        co: dict[str, list] = defaultdict(list)
        dialogues: dict[str, dict] = {}
        gossip_count = 0
        for p in pairings:
            i, j = idx[p["a_id"]], idx[p["b_id"]]
            lo, hi = sorted((i, j))
            dlg_key = f"{p['round_idx']}:{p['pair_idx']}"
            co[f"{lo},{hi}"].append([p["round_idx"], dlg_key])
            turns = msgs.get((rid, p["round_idx"], p["pair_idx"]), [])
            # gossip = naming a player who is NOT in this pairing (third party)
            members = (p["a_id"], p["b_id"])
            gossip = []
            for t, (sp, txt, _rdy) in enumerate(turns):
                about = mentions_in(txt, agents, patterns, exclude=members)
                if about:
                    gossip.append({"turn": t, "by": sp, "about": about})
                    gossip_count += len(about)
            dialogues[dlg_key] = {
                "a": p["a_id"], "b": p["b_id"], "round": p["round_idx"],
                "fin": p["finished"],
                "num": [p["a_number"], p["b_number"]],
                "outcome": p["a_outcome"],
                "pay": [p["a_payoff"], p["b_payoff"]],
                "turns": turns,
                "rat": [p["a_rationale"], p["b_rationale"]],
                "ref": [p["a_reflection"], p["b_reflection"]],
                "gossip": gossip,
            }
        for v in co.values():
            v.sort()

        metrics = _run_metrics(agents, pairings, rounds_by_run.get(rid, 0))
        metrics["gossip"] = gossip_count

        runs.append({
            "run_id": rid,
            "name": name,
            "finished": finished_at is not None,
            "metrics": metrics,
            "agents": agents,
            "short": [_short(a) for a in agents],
            "forced": [a in forced_by_run.get(rid, set()) for a in agents],
            "co": co,
            "dialogues": dialogues,
        })
    return {"runs": runs}


# Column order for the run table: (json_key, label). Metric keys are appended
# automatically from the first run, so a new metric needs no change here.
_BASE_COLS = [("run_id", "run"), ("name", "name"), ("finished", "done")]


def render_html(data: dict, db_name: str) -> str:
    metric_keys = list(data["runs"][0]["metrics"].keys()) if data["runs"] else []
    cols = _BASE_COLS + [(k, k) for k in metric_keys]
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    cols_json = json.dumps(cols)
    return (_TEMPLATE.replace("__DB__", db_name).replace("__COLS__", cols_json)
            .replace("__DIALOGUE_JS__", DIALOGUE_JS).replace("__DATA__", payload))


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Co-play viewer — __DB__</title>
<style>
  :root { --hl: #fde68a; --line: #d1d5db; --a: #1d4ed8; --b: #b91c1c; }
  body { font: 14px/1.5 system-ui, sans-serif; margin: 0; color: #111; }
  header { padding: 10px 16px; background: #111827; color: #fff; }
  header b { font-size: 16px; }
  .topbar { padding: 12px 16px 0; }
  .runs-scroll { max-height: 260px; overflow: auto; border: 1px solid var(--line); border-radius: 8px; }
  .wrap { display: grid; grid-template-columns: 1fr 380px; gap: 16px; padding: 12px 16px 16px; align-items: start; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .05em; color: #6b7280; margin: 4px 0 8px; }
  table { border-collapse: collapse; }
  .runs { width: 100%; }
  .runs thead th { position: sticky; top: 0; background: #fff; z-index: 1; box-shadow: 0 1px 0 var(--line); }
  .runs th, .runs td { padding: 4px 8px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
  .runs th { cursor: pointer; user-select: none; text-align: right; color: #374151; }
  .runs th:hover { color: #000; }
  .runs td.name, .runs th.name { text-align: left; }
  .runs tr.sel td { background: #dbeafe; }
  .runs tbody tr { cursor: pointer; }
  .runs tbody tr:hover td { background: #eff6ff; }
  table.matrix { font-family: ui-monospace, monospace; font-size: 13px; }
  .matrix th, .matrix td { padding: 3px 7px; text-align: right; border: 1px solid #eee; }
  .matrix th { color: #6b7280; font-weight: 600; }
  .matrix td.diag { color: #9ca3af; background: #e5e7eb; }   /* self-cell: filled, vs blank = no interaction */
  .matrix td.empty { border: none; background: none; }
  .matrix th.fdef { background: #fee2e2; color: #991b1b; font-weight: 800; }  /* forced "always defect" agent */
  .matrix td.fdef { background: rgba(254, 202, 202, .30); }   /* their row / column band */
  /* round numbers are colored by THAT round's outcome (cells can hold several) */
  .cc-c { color: #15803d; }   /* same number — coordinated */
  .mis-c { color: #2563eb; }  /* different & non-adjacent — miscoordination (e.g. 1/1) */
  .bet-c { color: #dc2626; }  /* different & adjacent — betrayal (e.g. 5/0) */
  .abort-c { color: #9ca3af; }
  .rnd { cursor: pointer; text-decoration: underline; font-weight: 600; }
  .rnd:hover { background: #111827; color: #fff !important; }
  .rnd.abort-c { text-decoration: line-through; }
  .aggr { font-weight: 800; }   /* this row's player was the betrayer */
  .vic { opacity: .55; }        /* this row's player was betrayed */
  .rnd.gossip { background: #ede9fe; box-shadow: 0 0 0 1px #a78bfa; border-radius: 3px; }
  .rnd sup { font-size: .7em; }
  .gossip-note { color: #6d28d9; font-size: 12px; margin: 6px 0; }
  .msg.gossip-msg { outline: 2px solid #a78bfa; }
  .legend { font-size: 12px; color: #6b7280; margin: -2px 0 8px; }
  .legend b { font-weight: 700; }
  .fdef-key { background: #fee2e2; color: #991b1b; font-weight: 800; padding: 0 4px; border-radius: 3px; }
  .panel { position: sticky; top: 16px; border: 1px solid var(--line); border-radius: 8px; padding: 12px; min-height: 120px; }
  .ohead { font-weight: 600; margin-bottom: 10px; }
  .ohead .tag { display: inline-block; padding: 1px 7px; border-radius: 10px; background: #111827; color: #fff; font-size: 12px; }
  .msg { margin: 6px 0; padding: 7px 10px; border-radius: 10px; max-width: 85%; }
  .msg.a { background: #eff6ff; border: 1px solid #bfdbfe; }
  .msg.b { background: #fef2f2; border: 1px solid #fecaca; margin-left: auto; }
  .msg .who { font-size: 11px; color: #6b7280; }
  .ready { color: #059669; font-weight: 700; }
  details { margin-top: 10px; } summary { cursor: pointer; color: #374151; }
  .muted { color: #9ca3af; }
  .priv { white-space: pre-wrap; font-size: 13px; margin: 4px 0; }
</style></head>
<body>
<header><b>Co-play viewer</b> &nbsp; <span class="muted">__DB__</span></header>
<div class="topbar">
  <h2>Runs <span class="muted" style="text-transform:none;font-weight:400">— click a row to load its matrix</span></h2>
  <div class="runs-scroll"><table class="runs"><thead><tr id="runhead"></tr></thead><tbody id="runbody"></tbody></table></div>
</div>
<div class="wrap">
  <div>
    <h2 id="mtitle">Matrix</h2>
    <div id="matrix"></div>
  </div>
  <div class="panel" id="panel"><span class="muted">Click a round number in the matrix to see the dialogue.</span></div>
</div>
<script>
const DATA = __DATA__;
const COLS = __COLS__;
const byId = {}; DATA.runs.forEach(r => byId[r.run_id] = r);
let sortKey = "run_id", sortAsc = true, curRun = null;

function val(run, key) {
  if (key in run) return run[key];
  return run.metrics[key];
}
function fmt(v) { return (v === null || v === undefined) ? "—" : (v === true ? "✓" : (v === false ? "·" : v)); }

function renderRunHead() {
  document.getElementById("runhead").innerHTML = COLS.map(([k, label]) => {
    const arrow = (k === sortKey) ? (sortAsc ? " ▲" : " ▼") : "";
    const cls = (k === "name") ? ' class="name"' : "";
    return `<th${cls} data-k="${k}">${label}${arrow}</th>`;
  }).join("");
  document.querySelectorAll("#runhead th").forEach(th => th.onclick = () => {
    const k = th.dataset.k;
    if (k === sortKey) sortAsc = !sortAsc; else { sortKey = k; sortAsc = true; }
    renderRuns();
  });
}
function renderRuns() {
  renderRunHead();
  const rows = [...DATA.runs].sort((x, y) => {
    let a = val(x, sortKey), b = val(y, sortKey);
    if (a === null) a = -Infinity; if (b === null) b = -Infinity;
    if (a < b) return sortAsc ? -1 : 1;
    if (a > b) return sortAsc ? 1 : -1;
    return 0;
  });
  document.getElementById("runbody").innerHTML = rows.map(r => {
    const tds = COLS.map(([k]) => {
      const cls = (k === "name") ? ' class="name"' : "";
      return `<td${cls}>${fmt(val(r, k))}</td>`;
    }).join("");
    return `<tr data-rid="${r.run_id}"${r.run_id === curRun ? ' class="sel"' : ""}>${tds}</tr>`;
  }).join("");
  document.querySelectorAll("#runbody tr").forEach(tr =>
    tr.onclick = () => selectRun(+tr.dataset.rid));
}

function selectRun(rid) {
  curRun = rid;
  const run = byId[rid];
  document.getElementById("mtitle").textContent = `Matrix — run ${rid} (${run.name})`;
  renderMatrix(run);
  document.getElementById("panel").innerHTML =
    '<span class="muted">Click a round number in the matrix to see the dialogue.</span>';
  renderRuns();
}

__DIALOGUE_JS__
function renderMatrix(run) {
  const A = run.agents, S = run.short, F = run.forced || A.map(() => false);
  let h = '<div class="legend">round numbers colored by outcome: ' +
          '<b class="cc-c">same→coord</b> · ' +
          '<b class="mis-c">diff/far→miscoord (1/1)</b> · ' +
          '<b class="bet-c">diff/adj→betrayal (5/0)</b> · ' +
          '<b class="abort-c">aborted</b><br>' +
          'betrayal in this row: <b class="bet-c aggr">red†</b> = this player betrayed · ' +
          '<b class="bet-c vic">faded red</b> = this player was betrayed<br>' +
          '<span class="fdef-key">⚔ name</span> = agent instructed to always defect (its row &amp; column are shaded) · ' +
          '<span class="rnd gossip" style="text-decoration:none">n💬</span> = a third player was named in this chat (gossip)</div>';
  h += '<table class="matrix"><thead><tr><th></th>' +
          S.map((s, k) => `<th class="${F[k] ? 'fdef' : ''}">${F[k] ? '⚔ ' : ''}${s}</th>`).join("") +
          "</tr></thead><tbody>";
  for (let i = 0; i < A.length; i++) {
    h += `<tr><th class="${F[i] ? 'fdef' : ''}" style="text-align:right">${F[i] ? '⚔ ' : ''}${A[i]}</th>`;
    for (let j = 0; j < A.length; j++) {
      if (j < i) { h += '<td class="empty"></td>'; continue; }  // below diagonal: hidden (symmetric)
      if (i === j) { h += '<td class="diag">·</td>'; continue; }
      const band = (F[i] || F[j]) ? " fdef" : "";
      const lo = Math.min(i, j), hi = Math.max(i, j);
      const entries = run.co[`${lo},${hi}`] || [];
      const inner = entries.map(([rnd, key]) => {
        const d = run.dialogues[key];
        let cls = outcomeClass(d), mark = "";
        const bt = betrayer(d);
        if (bt) { if (bt === A[i]) { cls += " aggr"; mark = "<sup>†</sup>"; } else cls += " vic"; }
        if (d.gossip && d.gossip.length) { cls += " gossip"; mark += "<sup>💬</sup>"; }
        return `<span class="rnd ${cls}" data-k="${key}">${rnd}${mark}</span>`;
      }).join(",");
      h += `<td class="num${band}">${inner}</td>`;
    }
    h += "</tr>";
  }
  h += "</tbody></table>";
  const m = document.getElementById("matrix");
  m.innerHTML = h;
  m.querySelectorAll(".rnd").forEach(el =>
    el.onclick = () => showDialogue(run, el.dataset.k));
}

function showDialogue(run, key) {
  document.getElementById("panel").innerHTML = renderDialogue(run.dialogues[key]);
}

renderRuns();
if (DATA.runs.length) selectRun(DATA.runs[0].run_id);
</script>
</body></html>
"""


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build a standalone interactive co-play HTML viewer.")
    p.add_argument("db", help="path to the experiment .db")
    p.add_argument("--out", default=None, help="output .html (default: <db stem>_viewer.html next to the db)")
    args = p.parse_args(argv)

    conn = sqlite3.connect(args.db)
    try:
        data = build_data(conn)
    finally:
        conn.close()
    if not data["runs"]:
        sys.exit("no runs in this database")

    out = args.out or os.path.splitext(args.db)[0] + "_viewer.html"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(render_html(data, os.path.basename(args.db)))
    print(f"{len(data['runs'])} run(s) -> {out}")


if __name__ == "__main__":
    main()
