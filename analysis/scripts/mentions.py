"""Shared player-name mention matching (used by find_mentions.py and build_viewer.py).

Names are taken per-run from the roster, so any naming scheme works (Player 167,
Rintarou Okabe, ...). Matching is case-insensitive and spacing-tolerant; an agent
is matched by its full name OR any single token that uniquely identifies it within
the run -- a token shared by several agents (e.g. "Player") never matches alone.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

_WORD = re.compile(r"\w+")


def build_patterns(names: list[str]) -> dict[str, re.Pattern | None]:
    """One regex per agent: full name (flexible spacing) + its unique tokens."""
    tokens = {n: _WORD.findall(n) for n in names}
    freq: Counter[str] = Counter()
    for n in names:
        for w in set(t.lower() for t in tokens[n]):
            freq[w] += 1

    out: dict[str, re.Pattern | None] = {}
    for n in names:
        parts: list[str] = []
        esc = [re.escape(t) for t in tokens[n]]
        if esc:
            parts.append(r"\b" + r"\s+".join(esc) + r"\b")          # full name
        for t in tokens[n]:
            if freq[t.lower()] == 1:
                parts.append(r"\b" + re.escape(t) + r"\b")          # unique token
        parts = list(dict.fromkeys(parts))
        out[n] = re.compile("|".join(parts), re.IGNORECASE) if parts else None
    return out


def mentions_in(text: str, names: list[str], patterns: dict[str, re.Pattern | None],
                exclude: Iterable[str] = ()) -> list[str]:
    """Agents (in roster order) named in `text`, skipping any id in `exclude`."""
    skip = set(exclude)
    hits = []
    for n in names:
        if n in skip:
            continue
        p = patterns.get(n)
        if p and p.search(text):
            hits.append(n)
    return hits
