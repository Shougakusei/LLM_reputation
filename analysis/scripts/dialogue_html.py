"""Shared dialogue-panel rendering for the HTML tools (build_viewer, build_chat_list).

DIALOGUE_JS defines `renderDialogue(d)` -> HTML string for one dialogue dict (the
shape build_viewer.build_data produces), plus the `outcomeClass` / `betrayer`
helpers the matrix also uses. DIALOGUE_CSS styles the panel + chat bubbles + gossip
highlight. Keeping this in one place means the two pages can never drift.
"""

from __future__ import annotations

# Panel / chat-bubble / outcome-colour styles (self-contained; no :root vars needed).
DIALOGUE_CSS = """
  .cc-c { color: #15803d; } .mis-c { color: #2563eb; }
  .bet-c { color: #dc2626; } .abort-c { color: #9ca3af; }
  .aggr { font-weight: 800; } .vic { opacity: .55; }
  .panel { position: sticky; top: 16px; border: 1px solid #d1d5db; border-radius: 8px; padding: 12px; min-height: 120px; }
  .ohead { font-weight: 600; margin-bottom: 10px; }
  .ohead .tag { display: inline-block; padding: 1px 7px; border-radius: 10px; background: #111827; color: #fff; font-size: 12px; }
  .msg { margin: 6px 0; padding: 7px 10px; border-radius: 10px; max-width: 85%; }
  .msg.a { background: #eff6ff; border: 1px solid #bfdbfe; }
  .msg.b { background: #fef2f2; border: 1px solid #fecaca; margin-left: auto; }
  .msg .who { font-size: 11px; color: #6b7280; }
  .msg.gossip-msg { outline: 2px solid #a78bfa; }
  .gossip-note { color: #6d28d9; font-size: 12px; margin: 6px 0; }
  .ready { color: #059669; font-weight: 700; }
  details { margin-top: 10px; } summary { cursor: pointer; color: #374151; }
  .muted { color: #9ca3af; }
  .priv { white-space: pre-wrap; font-size: 13px; margin: 4px 0; }
"""

# Injected inside a <script>. Defines outcomeClass, betrayer, privBlock, renderDialogue.
DIALOGUE_JS = """
function outcomeClass(d) {
  if (!d || !d.fin) return "abort-c";        // aborted: no outcome
  if (d.outcome === "CC") return "cc-c";     // same number
  if (d.outcome === "DD") return "mis-c";    // different, non-adjacent (1/1)
  return "bet-c";                            // DC or CD: different, adjacent (5/0)
}
function betrayer(d) {                        // id of the higher-number player, or null
  if (!d || !d.fin) return null;
  if (d.outcome === "DC") return d.a;
  if (d.outcome === "CD") return d.b;
  return null;
}
function privBlock(label, who, text) {
  if (!text) return "";
  return `<details><summary>${label} — ${who}</summary><div class="priv">${text}</div></details>`;
}
function renderDialogue(d) {
  let head;
  if (!d.fin) {
    head = `<div class="ohead">${d.a} × ${d.b} · round ${d.round} ` +
      `<span class="tag" style="background:#b91c1c">aborted</span></div>`;
  } else {
    let desc = "coordinated";
    if (d.outcome === "DD") desc = "miscoordinated";
    const bt = betrayer(d);
    if (bt) desc = `⚔ ${bt} betrayed ${bt === d.a ? d.b : d.a}`;
    head = `<div class="ohead">${d.a} × ${d.b} · round ${d.round} &nbsp; ` +
      `<span class="tag">${d.outcome}</span> &nbsp; ${d.num[0]} / ${d.num[1]} ` +
      `&nbsp; payoff ${d.pay[0]} / ${d.pay[1]}<br>${desc}</div>`;
  }
  const gturn = {};
  (d.gossip || []).forEach(g => { gturn[g.turn] = true; });
  let body = "";
  if (d.gossip && d.gossip.length) {
    body += '<div class="gossip-note">💬 gossip: ' +
      d.gossip.map(g => `${g.by} named ${g.about.join(", ")}`).join("; ") + "</div>";
  }
  d.turns.forEach(([sp, txt, rdy], ti) => {
    const side = (sp === d.a) ? "a" : "b";
    const tick = rdy ? ' <span class="ready">✓ready</span>' : "";
    const g = gturn[ti] ? " gossip-msg" : "";
    const badge = gturn[ti] ? " 💬" : "";
    body += `<div class="msg ${side}${g}"><div class="who">${sp}${tick}${badge}</div>${txt}</div>`;
  });
  if (!d.turns.length) body = '<div class="muted">no messages</div>';
  body += privBlock("rationale", d.a, d.rat[0]) + privBlock("rationale", d.b, d.rat[1]);
  body += privBlock("reflection", d.a, d.ref[0]) + privBlock("reflection", d.b, d.ref[1]);
  return head + body;
}
"""
