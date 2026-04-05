"""
Adaptive weight update logic for recruiter-feedback learning loop.

Given recruiter score + component signals, performs a bounded online update:

    prediction = sum(weight_i * component_i)
    error      = feedback_score - prediction
    weight_i'  = clip(weight_i + lr * confidence * error_signal * component_strength_i)

Weights are normalised after each update so the system stays stable.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

from utils.config import (
    EMA_ALPHA,
    WEIGHT_MIN,
    WEIGHT_MAX,
    FINAL_BLEND_MIN,
    FINAL_BLEND_MAX,
    W_COSINE,
    W_JACCARD,
    W_EXP,
    W_ATS,
    W_FINAL_CE,
    W_FINAL_HYBRID,
)

logger = logging.getLogger(__name__)
_SCORE_SCALE = 100.0
_LEARNING_RATE = 0.10
_MAX_STEP_DELTA = 0.05
_FINAL_BLEND_LR = 0.01
_FINAL_BLEND_MAX_DELTA = 0.01


@dataclass
class Weights:
    """Mutable weight vector used by hybrid ranking formula."""
    cosine:  float = W_COSINE
    jaccard: float = W_JACCARD
    exp:     float = W_EXP
    ats:     float = W_ATS

    def as_dict(self) -> dict[str, float]:
        return {
            "cosine":  self.cosine,
            "jaccard": self.jaccard,
            "exp":     self.exp,
            "ats":     self.ats,
        }

    def clamp_and_normalise(self) -> None:
        """Clamp each weight then re-normalise so they sum to 1.0."""
        self.cosine  = max(WEIGHT_MIN, min(WEIGHT_MAX, self.cosine))
        self.jaccard = max(WEIGHT_MIN, min(WEIGHT_MAX, self.jaccard))
        self.exp     = max(WEIGHT_MIN, min(WEIGHT_MAX, self.exp))
        self.ats     = max(WEIGHT_MIN, min(WEIGHT_MAX, self.ats))
        total = self.cosine + self.jaccard + self.exp + self.ats
        if total > 0:
            self.cosine  /= total
            self.jaccard /= total
            self.exp     /= total
            self.ats     /= total


def _clip_blend(v: float) -> float:
    return max(FINAL_BLEND_MIN, min(FINAL_BLEND_MAX, float(v)))


class WeightUpdater:
    """
    Thread-safe adaptive updater driven by recruiter labels.

    - Recruiter score > predicted  →  increase weights of strong-signal components.
    - Recruiter score < predicted  →  decrease weights of strong-signal components.
    - Update magnitude clamped to _MAX_STEP_DELTA per event for stability.
    """

    def __init__(self, alpha: float = EMA_ALPHA):
        self._lock = threading.Lock()
        self._weights = Weights()
        self._final_blend: dict[str, float] = {
            "ce":     float(W_FINAL_CE),
            "hybrid": float(W_FINAL_HYBRID),
        }
        self._normalise_blend()
        self._alpha = alpha
        self._history: list[dict] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalise_blend(self) -> None:
        ce = _clip_blend(self._final_blend.get("ce", W_FINAL_CE))
        hy = _clip_blend(self._final_blend.get("hybrid", W_FINAL_HYBRID))
        total = ce + hy
        if total <= 0:
            ce, hy = W_FINAL_CE, W_FINAL_HYBRID
            total = ce + hy
        self._final_blend = {"ce": ce / total, "hybrid": hy / total}

    @staticmethod
    def _to_score(value: float | None) -> float | None:
        """Accept only values in [0, 100]; return None otherwise."""
        if value is None:
            return None
        try:
            v = float(value)
        except Exception:
            return None
        return v if 0.0 <= v <= _SCORE_SCALE else None

    def _validated_components(self, raw: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for key in ("cosine", "jaccard", "exp", "ats"):
            val = self._to_score(raw.get(key))
            if val is not None:
                cleaned[key] = val
        return cleaned

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def weights(self) -> dict[str, float]:
        with self._lock:
            return self._weights.as_dict()

    @property
    def final_blend_weights(self) -> dict[str, float]:
        with self._lock:
            return dict(self._final_blend)

    def process_feedback(
        self,
        candidate_id: str,
        score: float,
        component_scores: dict[str, float],
    ) -> dict[str, float]:
        """Apply one feedback event and return updated hybrid weight dict."""
        feedback = self._to_score(score)
        if feedback is None:
            logger.warning("Invalid feedback score '%s' — skipping update.", score)
            return self.weights

        comps = self._validated_components(component_scores)
        if not comps:
            # Neutral fallback so feedback still produces a learning signal.
            comps = {k: _SCORE_SCALE * 0.5 for k in ("cosine", "jaccard", "exp", "ats")}
            logger.info("Neutral fallback components used for %s.", candidate_id)

        with self._lock:
            w = self._weights
            current = w.as_dict()

            prediction = sum(
                current[k] * comps.get(k, _SCORE_SCALE * 0.5)
                for k in ("cosine", "jaccard", "exp", "ats")
            )
            error = feedback - prediction
            # Confidence: higher when feedback is far from the neutral midpoint.
            confidence = max(0.40, abs(feedback - _SCORE_SCALE * 0.5) / (_SCORE_SCALE * 0.5))
            error_signal = error / _SCORE_SCALE

            for key in ("cosine", "jaccard", "exp", "ats"):
                comp_strength = max(0.0, min(1.0, comps.get(key, _SCORE_SCALE * 0.5) / _SCORE_SCALE))
                delta = _LEARNING_RATE * confidence * error_signal * comp_strength
                delta = max(-_MAX_STEP_DELTA, min(_MAX_STEP_DELTA, delta))
                setattr(w, key, getattr(w, key) + delta)

            w.clamp_and_normalise()
            updated = w.as_dict()

            # Update final-blend weights (CE vs Hybrid).
            ce_score = self._to_score(component_scores.get("ce")) or _SCORE_SCALE * 0.5
            hy_score = self._to_score(component_scores.get("hybrid")) or _SCORE_SCALE * 0.5

            blend = dict(self._final_blend)
            final_pred = blend["ce"] * ce_score + blend["hybrid"] * hy_score
            final_err  = (feedback - final_pred) / _SCORE_SCALE

            ce_strength = max(0.0, min(1.0, ce_score / _SCORE_SCALE))
            hy_strength = max(0.0, min(1.0, hy_score / _SCORE_SCALE))

            ce_delta = max(-_FINAL_BLEND_MAX_DELTA, min(_FINAL_BLEND_MAX_DELTA,
                           _FINAL_BLEND_LR * confidence * final_err * ce_strength))
            hy_delta = max(-_FINAL_BLEND_MAX_DELTA, min(_FINAL_BLEND_MAX_DELTA,
                           _FINAL_BLEND_LR * confidence * final_err * hy_strength))

            self._final_blend["ce"]     = blend["ce"]     + ce_delta
            self._final_blend["hybrid"] = blend["hybrid"] + hy_delta
            self._normalise_blend()
            final_blend = dict(self._final_blend)

            self._history.append({
                "candidate_id":      candidate_id,
                "score":             round(feedback, 2),
                "prediction_before": round(prediction, 2),
                "error":             round(error, 2),
                "component_scores":  dict(comps),
                "weights_after":     dict(updated),
                "final_blend_after": dict(final_blend),
            })
            logger.info(
                "Weights updated after score=%.1f for %s: %s",
                feedback, candidate_id, updated,
            )
            return dict(updated)

    def get_history(self) -> list[dict]:
        with self._lock:
            return list(self._history)

    def reset(self) -> None:
        """Reset weights and history to defaults."""
        with self._lock:
            self._weights = Weights()
            self._final_blend = {"ce": float(W_FINAL_CE), "hybrid": float(W_FINAL_HYBRID)}
            self._normalise_blend()
            self._history.clear()
