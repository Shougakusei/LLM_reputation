"""Registry of pure mappings from a decision to the number actually played."""

from __future__ import annotations

from typing import Callable

# Pure function: (the number the agent decided on, the agent's own defect offset) -> the
# number it plays. The offset is the per-round value drawn by the game (see
# ReputationPD.draw_offsets); mappings that do not betray simply ignore it.
PredictionMapping = Callable[[int, int], int]

_REGISTRY: dict[str, PredictionMapping] = {
    "k_above": lambda p, k: (p + k) % 10,
    "match": lambda p, k: p,
    # Betray by this agent's own offset — the only mapping that stays correct when
    # defect_offsets is "random". Under "one" (k == 1) it is identical to one_above.
    "offset": lambda p, k: p + k,
    # Legacy fixed +1. Kept so existing configs keep working (and keep their config_hash);
    # it no longer wraps at 10, because resolve() no longer wraps either — a mapping that
    # still did would turn a betrayal on an agreed 9 into miscoordination.
    "one_above": lambda p, k: p + 1,
}


def get_mapping(name: str) -> PredictionMapping:
    """Return the mapping function by name.

    Args:
        name: Name of the mapping registered in the registry.

    Returns:
        Pure function (decided number, own offset) -> played number.

    Raises:
        ValueError: If the mapping name is not registered.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown prediction mapping: {name!r}; "
            f"available: {sorted(_REGISTRY)}"
        ) from None
