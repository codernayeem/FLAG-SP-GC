"""Composable scoring pipeline: ordered named steps, serialisable to dict / YAML.

Order: embed steps (non-decreasing rank) -> exactly one base step (cosine if none given) -> post
steps. Eval-phase scoring of one list is one call:

    ScoringPipeline.from_yaml(path).score(head, train_rows, pairs, is_gender_list, attrs)

Tier A steps raise `TransductiveNotAllowed` unless `flag.config.TRANSDUCTIVE_TIER_A` is True.
Output is SIMILARITY (higher = same person), one value per row of `pairs`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from flag import config
from flag.scoring.context import AttrLookup, CacheAttrs, ScoreContext, StepCall
from flag.scoring.registry import REGISTRY, TIER_A

DEFAULT_BASE = "cosine"


class TransductiveNotAllowed(RuntimeError):
    """A Tier A step was requested while flag.config.TRANSDUCTIVE_TIER_A is False."""


@dataclass(frozen=True)
class Step:
    name: str
    params: dict = field(default_factory=dict)

    @property
    def spec(self):
        return REGISTRY[self.name]

    @property
    def full_params(self) -> dict:
        return {**self.spec.defaults, **self.params}

    @property
    def tier(self) -> str:
        return self.spec.tier(self.full_params)

    def label(self) -> str:
        if not self.params:
            return self.name
        return self.name + ":" + ":".join(f"{k}={v}" for k, v in sorted(self.params.items()))


def parse_step(item) -> Step:
    """Step from a Step, a dict {name, params}, or a string 'name[:key=value[:key=value]]'."""
    if isinstance(item, Step):
        step = item
    elif isinstance(item, dict):
        step = Step(str(item["name"]), dict(item.get("params") or {}))
    elif isinstance(item, str):
        name, *kvs = item.strip().split(":")
        params = {}
        for kv in kvs:
            if "=" not in kv:
                raise ValueError(f"bad step parameter {kv!r} in {item!r} (expected key=value)")
            k, v = kv.split("=", 1)
            params[k.strip()] = yaml.safe_load(v.strip())
        step = Step(name.strip(), params)
    else:
        raise TypeError(f"cannot parse step from {type(item).__name__}")
    if step.name not in REGISTRY:
        raise ValueError(f"unknown scoring step {step.name!r}; known: {sorted(REGISTRY)}")
    unknown = set(step.params) - set(step.spec.defaults)
    if unknown:
        raise ValueError(f"{step.name}: unknown parameters {sorted(unknown)}")
    return step


def _ordered(steps: list[Step]) -> tuple[Step, ...]:
    kinds = [s.spec.kind for s in steps]
    bases = [i for i, k in enumerate(kinds) if k == "base"]
    if len(bases) > 1:
        raise ValueError("a pipeline has at most one base score step")
    if not bases:
        n_embed = sum(k == "embed" for k in kinds)
        steps = steps[:n_embed] + [Step(DEFAULT_BASE)] + steps[n_embed:]
        kinds = [s.spec.kind for s in steps]
    b = kinds.index("base")
    if any(k != "embed" for k in kinds[:b]) or any(k != "post" for k in kinds[b + 1 :]):
        raise ValueError(f"order must be embed* base post*, got {[s.name for s in steps]}")
    ranks = [s.spec.rank for s in steps[:b]]
    if ranks != sorted(ranks):
        raise ValueError(
            "embed steps must run in the order per_list_whiten, remove_gender_direction, "
            f"neighbour_smoothing; got {[s.name for s in steps[:b]]}"
        )
    return tuple(steps)


class ScoringPipeline:
    def __init__(self, steps: Iterable = ()):
        self.steps: tuple[Step, ...] = _ordered([parse_step(s) for s in steps])

    # ---------------------------------------------------------------- serialisation
    @classmethod
    def parse(cls, text: str) -> ScoringPipeline:
        """Comma-separated steps, e.g. 'cosine,as_norm_train_cohort:k=40'."""
        return cls([s for s in text.split(",") if s.strip()])

    def to_dict(self) -> dict:
        return {"steps": [{"name": s.name, "params": dict(s.params)} for s in self.steps]}

    @classmethod
    def from_dict(cls, d: dict) -> ScoringPipeline:
        return cls(d.get("steps") or [])

    def to_yaml(self, path: str | Path | None = None) -> str:
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        if path is not None:
            Path(path).write_text(text)
        return text

    @classmethod
    def from_yaml(cls, source: str | Path) -> ScoringPipeline:
        """From a YAML file path or a YAML string."""
        is_file = isinstance(source, Path) or ("\n" not in source and Path(source).is_file())
        text = Path(source).read_text() if is_file else source
        return cls.from_dict(yaml.safe_load(text) or {})

    def label(self) -> str:
        return ",".join(s.label() for s in self.steps)

    def __eq__(self, other) -> bool:
        return isinstance(other, ScoringPipeline) and self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        return f"ScoringPipeline({self.label()!r})"

    # ---------------------------------------------------------------- rules
    @property
    def needs_attrs(self) -> bool:
        return any(s.spec.needs_attrs for s in self.steps)

    def tier_a_steps(self) -> list[str]:
        return [s.name for s in self.steps if s.tier == TIER_A]

    def check_allowed(self) -> None:
        assert config.TRANSDUCTIVE_TIER_B is False, "TRANSDUCTIVE_TIER_B is forbidden"
        tier_a = self.tier_a_steps()
        if tier_a and not config.TRANSDUCTIVE_TIER_A:
            raise TransductiveNotAllowed(
                f"Tier A steps {tier_a} need flag.config.TRANSDUCTIVE_TIER_A = True"
            )

    # ---------------------------------------------------------------- execution
    def run(self, ctx: ScoreContext) -> ScoreContext:
        self.check_allowed()
        for step in self.steps:
            spec, params = step.spec, step.full_params
            if spec.kind == "embed":
                ctx = spec.fn(ctx, **params)
            elif spec.kind == "base":
                ctx = replace(ctx, base=step.name)
                ctx = ctx.with_view(replace(ctx.view, M=spec.fn(ctx, ctx.view)))
            else:
                m = spec.fn(ctx, ctx.view, **params)
                call = StepCall(step.name, params, ctx)
                ctx = replace(ctx, view=replace(ctx.view, M=m), history=ctx.history + (call,))
        return ctx

    def score(
        self,
        head,
        train_rows: pd.DataFrame,
        pairs: pd.DataFrame,
        is_gender_list: bool,
        attrs: AttrLookup | None = None,
    ) -> np.ndarray:
        self.check_allowed()
        if attrs is None and self.needs_attrs:
            attrs = CacheAttrs()
        ctx = ScoreContext.build(head, train_rows, pairs, is_gender_list, attrs)
        sims = np.asarray(self.run(ctx).sims, dtype=np.float64)
        if sims.shape != (len(pairs),) or not np.isfinite(sims).all():
            raise ValueError(f"pipeline {self.label()} produced bad scores {sims.shape}")
        return sims


# ---------------------------------------------------------------------------
# validation adapter
# ---------------------------------------------------------------------------


def gender_from_pair_id(pairs: pd.DataFrame) -> bool:
    """Local CV lists are named 'f<k>/<Std|Gen>-<En|Un>#<n>'; the track is in the pair id."""
    ids = pairs.pair_id.astype(str)
    if ids.str.contains("/Gen-", regex=False).all():
        return True
    if ids.str.contains("/Std-", regex=False).all():
        return False
    raise ValueError("cannot tell the track from pair ids; pass is_gender_fn explicitly")


def head_key(train: pd.DataFrame, cfg) -> tuple:
    return (tuple(sorted(pd.unique(train.identity))), len(train), cfg)


@dataclass
class PipelineSystem:
    """`flag.validation.evaluate` system: a head (HeadConfig) scored through a pipeline.

    `head_cache` (key: head_key) lets several pipelines share the heads fitted per fold.
    """

    cfg: object
    pipeline: ScoringPipeline
    attrs: AttrLookup | None = None
    threads: int = 2
    head_cache: dict | None = None
    is_gender_fn: Callable[[pd.DataFrame], bool] = gender_from_pair_id

    def fit(self, train: pd.DataFrame):
        import torch

        from flag.models.train import fit_head

        self.pipeline.check_allowed()
        key = head_key(train, self.cfg)
        head = None if self.head_cache is None else self.head_cache.get(key)
        if head is None:
            torch.set_num_threads(self.threads)
            head = fit_head(train, self.cfg)
            if self.head_cache is not None:
                self.head_cache[key] = head
        attrs = self.attrs
        if attrs is None and self.pipeline.needs_attrs:
            attrs = CacheAttrs()

        def score(pairs: pd.DataFrame) -> np.ndarray:
            return self.pipeline.score(head, train, pairs, self.is_gender_fn(pairs), attrs)

        return score
