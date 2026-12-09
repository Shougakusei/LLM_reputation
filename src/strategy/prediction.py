"""Prediction strategy: predict the partner's number, then map it to a choice."""

from __future__ import annotations

from src.core.agent import Agent, Phase, PhaseKind
from src.core.config import GameCfg
from src.games.prompts import predict_context
from src.strategy.base import Decision
from src.strategy.mappings import PredictionMapping


class PredictionStrategy:
    """Prediction strategy: the agent predicts the partner's number, the mapping gives the choice."""

    def __init__(self, mapping: PredictionMapping, game_cfg: GameCfg):
        """Initialize the strategy with a prediction-to-choice mapping.

        Args:
            mapping: Pure function (predicted number, own defect offset) -> own choice.
            game_cfg: Game configuration (predict_prompt template and rationale flag).
        """
        self._mapping = mapping
        self._game = game_cfg
        self._rationale = game_cfg.rationale

    async def decide(self, agent: Agent, partner_id: str, round: int, feed: str,
                     reason: str = "", offset: int = 1,
                     partner_offset: int = 1, *, k: int | None = None) -> Decision:
        """Ask for a prediction of the partner's number and map it to the final choice.

        Args:
            agent: The agent making the decision.
            partner_id: Partner identifier in the current round.
            round: Round number.
            feed: Rendered negotiation history.
            reason: Why the chat closed (for the closing line in the prompt, same as in decide).
            offset: This agent's defect offset for the round (used by the "offset" mapping).
            partner_offset: The partner's offset — shown to the agent, never applied to it.

        Returns:
            Decision with the final number (after mapping), the prediction, and the rationale.
        """
        offset = offset if k is None else k
        res = await agent.act(
            Phase(PhaseKind.PREDICT,
                  predict_context(self._game, partner_id, round, feed, agent.score, reason,
                                  my_step=offset, partner_step=partner_offset),
                  game_cfg=self._game)
        )
        predicted = res.data["number"]
        rationale = res.data["rationale"] if self._rationale else ""
        return Decision(
            number=self._mapping(predicted, offset),
            rationale=rationale,
            predicted=predicted,
            predicted_rationale=rationale if self._rationale else None,
            usage=res.usage,
            calls=res.calls,
        )
