"""Direct strategy: the agent picks a number right away via the DECIDE phase."""

from __future__ import annotations

from src.core.agent import Agent, Phase, PhaseKind
from src.core.config import GameCfg
from src.games.prompts import decide_context
from src.strategy.base import Decision
from src.strategy.mappings import PredictionMapping, get_mapping


class DirectStrategy:
    """Strategy of picking a number directly, without a prediction step."""

    def __init__(self, game_cfg: GameCfg, mapping: PredictionMapping | None = None):
        """Initialize the strategy with the game configuration.

        Args:
            game_cfg: Game configuration (static decide_prompt template + rationale flag).
            mapping: (decided number, own defect offset) -> played number (default: played
                as decided). The agent never learns about it: its memory and the record carry
                the played number, so an honest agent can be undercut by construction.
        """
        self._game = game_cfg
        self._rationale = game_cfg.rationale
        self._mapping = mapping or get_mapping("match")

    async def decide(self, agent: Agent, partner_id: str, round: int, feed: str,
                     reason: str = "", offset: int = 1,
                     partner_offset: int = 1, *, k: int | None = None) -> Decision:
        """Ask the agent for the final number choice in the DECIDE phase.

        Args:
            agent: The agent making the decision.
            partner_id: Partner identifier in the current round.
            round: Round number.
            feed: Rendered negotiation history.
            reason: Why the chat closed (for the closing line in the prompt).
            offset: This agent's defect offset for the round (used by the "offset" mapping).
            partner_offset: The partner's offset — shown to the agent, never applied to it.

        Returns:
            Decision with the chosen number and rationale (no prediction).
        """
        offset = offset if k is None else k
        res = await agent.act(
            Phase(PhaseKind.DECIDE,
                  decide_context(self._game, partner_id, round, feed, agent.score, reason,
                                 my_step=offset, partner_step=partner_offset),
                  game_cfg=self._game)
        )
        return Decision(
            number=self._mapping(res.data["number"], offset),
            rationale=res.data["rationale"] if self._rationale else "",
            usage=res.usage,
            calls=res.calls,
        )
