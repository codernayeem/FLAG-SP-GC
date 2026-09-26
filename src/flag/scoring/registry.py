"""Registry of scoring steps: kind, default parameters, transductive tier, ordering rank."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from flag.scoring import steps, transductive

TRAIN = "train"  # training statistics only, always allowed
TIER_A = "A"  # uses the unlabelled unique files of the list, gated by TRANSDUCTIVE_TIER_A


@dataclass(frozen=True)
class StepSpec:
    name: str
    kind: str  # embed | base | post
    fn: Callable
    defaults: dict = field(default_factory=dict)
    tier: Callable[[dict], str] = lambda params: TRAIN
    rank: int = 0  # ordering among embed steps (non-decreasing)
    needs_attrs: bool = False


def _const(tier: str) -> Callable[[dict], str]:
    return lambda params: tier


# fmt: off
_SPECS = [
    StepSpec("per_list_whiten", "embed", transductive.per_list_whiten,
             {"modalities": ["face", "voice"], "whiten": False, "shrinkage": 0.1},
             _const(TIER_A), rank=0),
    StepSpec("remove_gender_direction", "embed", steps.remove_gender_direction,
             {"C": 1.0, "only_gender_lists": False}, rank=1),
    StepSpec("neighbour_smoothing", "embed", transductive.neighbour_smoothing,
             {"k": 5, "tau": 0.5, "modalities": ["face", "voice"]}, _const(TIER_A), rank=2),
    StepSpec("cosine", "base", steps.cosine),
    StepSpec("neg_l2", "base", steps.neg_l2),
    StepSpec("as_norm_train_cohort", "post", steps.as_norm_train_cohort, {"k": 30}),
    StepSpec("as_norm_list_cohort", "post", transductive.as_norm_list_cohort, {"k": 30},
             _const(TIER_A)),
    StepSpec("gender_mismatch_penalty", "post", steps.gender_mismatch_penalty, {"w": 0.2},
             needs_attrs=True),
    StepSpec("per_gender_znorm", "post", steps.per_gender_znorm,
             {"hi": 0.9, "lo": 0.1, "stats": "train"},
             lambda params: TIER_A if params.get("stats") == "list" else TRAIN,
             needs_attrs=True),
]
# fmt: on

REGISTRY: dict[str, StepSpec] = {s.name: s for s in _SPECS}
