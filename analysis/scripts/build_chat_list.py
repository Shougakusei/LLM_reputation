"""Build a standalone HTML list of every chat, sorted by length (longest first).

Purpose: manually verify gossip recall. Gossip chats tend to be long, so sorting by
message count puts the likely gossip near the top; click any row to read the full
dialogue (with the detector's 💬 gossip marking shown) and confirm nothing was
missed. Each row locates the chat: run, name, round, pair, both players.

    uv run python analysis/scripts/build_chat_list.py db/qwen/qwen.db
    uv run python analysis/scripts/build_chat_list.py big.db --out chats.html

Output defaults to <db stem>_chats.html next to the db. Reuses build_viewer.build_data
(so mention/gossip detection is identical) and the shared dialogue panel (dialogue_html).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

from build_viewer import build_data
from dialogue_html import DIALOGUE_CSS, DIALOGUE_JS


def build_chats(conn: sqlite3.Connection) -> list[dict]:
    chats = []
    for run in build_data(conn)["runs"]:
        for key, d in run["dialogues"].items():
            rnd, pair = key.split(":")
            chats.append({
                "msgs": len(d["turns"]),
                "gossip": len(d.get("gossip", [])),
                "run_id": run["run_id"],
                "name": run["name"],
                "round": int(rnd),
                "pair": int(pair),
                "a": d["a"], "b": d["b"],
                "d": d,
            })
    chats.sort(key=lambda c: (-c["msgs"], c["run_id"], c["round"], c["pair"]))
    return chats


def _summary(chats: list[dict]) -> str:
    g = [c["msgs"] for c in chats if c["gossip"]]
    n = [c["msgs"] for c in chats if not c["gossip"]]
    mg = sum(g) / len(g) if g else 0.0
    mn = sum(n) / len(n) if n else 0.0
    return (f"{len(chats)} chats · {len(g)} with gossip "
            f"(mean {mg:.2f} msgs vs {mn:.2f} without)")


def render_html(chats: list[dict], db_name: str) -> str:
    payload = json.dumps(chats, ensure_ascii=False).replace("</", "<\\/")
    return (_TEMPLATE.replace("__DB__", db_name)
            .replace("__SUMMARY__", _summary(chats))
            .replace("__DIALOGUE_CSS__", DIALOGUE_CSS)
            .replace("__DIALOGUE_JS__", DIALOGUE_JS)
            .replace("__CHATS__", payload))


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Chats — __DB__</title>
<style>
  body { font: 14px/1.5 system-ui, sans-serif; margin: 0; color: #111; }
  header { padding: 10px 16px; background: #111827; color: #fff; }
  header b { font-size: 16px; }
  .wrap { display: grid; grid-template-columns: 1fr 400px; gap: 16px; padding: 16px; align-items: start; }
  .chats-scroll { max-height: 84vh; overflow: auto; border: 1px solid #d1d5db; border-radius: 8px; }
  .chats { border-collapse: collapse; width: 100%; font-size: 13px; }
  .chats th, .chats td { padding: 4px 9px; border-bottom: 1px solid #eee; text-align: right; white-space: nowrap; }
  .chats th { position: sticky; top: 0; background: #fff; cursor: pointer; user-select: none; color: #374151; box-shadow: 0 1px 0 #d1d5db; }
  .chats th:hover { color: #000; }
  .chats .players, .chats .name { text-align: left; }
  .chats td.gossip { color: #6d28d9; font-weight: 700; }
  .chats tbody tr { cursor: pointer; }
  .chats tbody tr:hover td { background: #eff6ff; }
  .chats tr.sel td { background: #dbeafe; }
  .chats tr.has-g td.msgs { font-weight: 800; }
__DIALOGUE_CSS__
</style></head>
<body>
<header><b>Chats</b> &nbsp; <span class="muted">__DB__</span> &nbsp;·&nbsp; __SUMMARY__ &nbsp;·&nbsp;
  <span class="muted">longest first — click a row to read it</span></header>
<div class="wrap">
  <div class="chats-scroll"><table class="chats"><thead><tr id="chead"></tr></thead><tbody id="cbody"></tbody></table></div>
  <div class="panel" id="panel"><span class="muted">Click a chat row to read the dialogue.</span></div>
</div>
<script>
const CHATS = __CHATS__;
const COLS = [["msgs","msgs"],["gossip","💬"],["run_id","run"],["name","name"],
              ["round","rnd"],["pair","pair"],["players","players"]];
__DIALOGUE_JS__
let sortKey = "msgs", sortAsc = false, sel = -1;

function cval(c, k) { return (k === "players") ? (c.a + " × " + c.b) : c[k]; }
function fmtCell(c, k) {
  if (k === "gossip") return c.gossip ? ("💬" + (c.gossip > 1 ? c.gossip : "")) : "";
  return cval(c, k);
}
function sortedIdx() {
  const idx = CHATS.map((_, i) => i);
  idx.sort((x, y) => {
    let a = cval(CHATS[x], sortKey), b = cval(CHATS[y], sortKey);
    if (a < b) return sortAsc ? -1 : 1;
    if (a > b) return sortAsc ? 1 : -1;
    return 0;
  });
  return idx;
}
function render() {
  document.getElementById("chead").innerHTML = COLS.map(([k, label]) => {
    const arrow = (k === sortKey) ? (sortAsc ? " ▲" : " ▼") : "";
    return `<th class="${k}" data-k="${k}">${label}${arrow}</th>`;
  }).join("");
  document.querySelectorAll("#chead th").forEach(th => th.onclick = () => {
    const k = th.dataset.k;
    if (k === sortKey) sortAsc = !sortAsc;
    else { sortKey = k; sortAsc = (k === "players" || k === "name"); }
    render();
  });
  document.getElementById("cbody").innerHTML = sortedIdx().map(i => {
    const c = CHATS[i];
    const tds = COLS.map(([k]) => `<td class="${k}">${fmtCell(c, k)}</td>`).join("");
    return `<tr data-i="${i}" class="${i === sel ? 'sel' : ''} ${c.gossip ? 'has-g' : ''}">${tds}</tr>`;
  }).join("");
  document.querySelectorAll("#cbody tr").forEach(tr =>
    tr.onclick = () => showChat(+tr.dataset.i));
}
function showChat(i) {
  sel = i;
  document.getElementById("panel").innerHTML = renderDialogue(CHATS[i].d);
  render();
}
render();
</script>
</body></html>
"""


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build a standalone HTML chat list (sorted by length).")
    p.add_argument("db", help="path to the experiment .db")
    p.add_argument("--out", default=None, help="output .html (default: <db stem>_chats.html next to the db)")
    args = p.parse_args(argv)

    conn = sqlite3.connect(args.db)
    try:
        chats = build_chats(conn)
    finally:
        conn.close()
    if not chats:
        sys.exit("no chats in this database")

    out = args.out or os.path.splitext(args.db)[0] + "_chats.html"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(render_html(chats, os.path.basename(args.db)))
    print(f"{len(chats)} chats -> {out}")


if __name__ == "__main__":
    main()
