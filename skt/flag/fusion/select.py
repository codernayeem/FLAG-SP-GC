"""System selection, diversity report, acceptance test and application to dev lists.

A *group* is a set of local-CV conditions whose fused weights are shared:
- "all": every available condition (default).
- "heard" (Std-En, Gen-En) and "unheard" (Std-Un, Gen-Un) with `per_condition=True`. When no
  unheard-proxy lists exist, the unheard group is fitted on the heard lists and says so.
Dev lists map to groups by language: English -> heard, Bangla -> unheard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from flag.config import HEARD
from flag.fusion.core import NormStats, fuse
from flag.fusion.data import CVList, subset
from flag.fusion.fit import (
    GRID_STEP,
    MAX_GRID_SYSTEMS,
    METHODS,
    NestedResult,
    condition_eers,
    fit_weights,
    nested_cv,
)
from flag.metrics import bootstrap_eer_ci

RHO_MAX = 0.97
HEARD_CONDITIONS = ("Std-En", "Gen-En")
UNHEARD_CONDITIONS = ("Std-Un", "Gen-Un")


def _r(x: float) -> float:
    return round(float(x), 3)


def diversity(lists: list[CVList], names: list[str]) -> dict:
    """Spearman correlation between systems within each list, and its mean over lists."""
    per_list, mats = {}, []
    for tl in lists:
        k = len(names)
        if k == 1:
            rho = np.ones((1, 1))
        elif k == 2:
            r = spearmanr(tl.scores[:, 0], tl.scores[:, 1])[0]
            rho = np.array([[1.0, r], [r, 1.0]])
        else:
            rho = np.asarray(spearmanr(tl.scores)[0], dtype=np.float64)
        rho = np.nan_to_num(rho, nan=0.0)
        mats.append(rho)
        per_list[tl.name] = [[_r(v) for v in row] for row in rho]
    mean = np.mean(mats, axis=0)
    return {
        "systems": names,
        "mean_spearman": [[_r(v) for v in row] for row in mean],
        "per_list": per_list,
        "_mean": mean,
    }


def single_system_eers(lists: list[CVList], norm: str) -> list[dict[str, float]]:
    """Per-condition EER of each system alone, with the same per-list norm as the fusion."""
    out = []
    for j in range(lists[0].scores.shape[1]):
        sub = subset(lists, [j])
        out.append(condition_eers(sub, [_single(tl, norm) for tl in sub]))
    return out


def _single(tl: CVList, norm: str) -> np.ndarray:
    # A single system under zscore_fixed is a global affine map: pooled EER equals the raw one.
    return tl.scores[:, 0] if norm == "zscore_fixed" else fuse(tl.scores, [1.0], norm)


def _best_nested(
    lists: list[CVList], idx: list[int], norm: str, methods: tuple[str, ...], step: float, seed: int
) -> tuple[NestedResult, dict[str, dict]]:
    sub = subset(lists, idx)
    if len(idx) == 1:
        fused = [_single(tl, norm) for tl in sub]
        res = NestedResult("single", fused, {}, condition_eers(sub, fused))
        return res, {}
    table = {}
    best = None
    for m in methods:
        if m == "grid" and len(idx) > MAX_GRID_SYSTEMS:
            continue
        if m == "logistic" and norm == "rank":
            continue  # logistic fusion is defined on z-scores only
        res = nested_cv(sub, m, norm, step, seed)
        table[m] = {**{c: _r(v) for c, v in res.conditions.items()}, "overall": _r(res.overall)}
        if best is None or res.overall < best.overall:
            best = res
    if best is None:
        raise ValueError(f"no fusion method applies to {len(idx)} systems with norm {norm}")
    return best, table


def _ci_half_width(lists: list[CVList], fused: list[np.ndarray], n_boot: int, seed: int) -> float:
    """Mean over conditions of half the identity-bootstrap 95% CI width (percent)."""
    halves = []
    for cond in sorted({tl.condition for tl in lists}):
        idx = [i for i, tl in enumerate(lists) if tl.condition == cond]
        y = np.concatenate([lists[i].labels for i in idx])
        s = np.concatenate([fused[i] for i in idx])
        g = np.concatenate([np.char.add(f"{lists[i].fold}:", lists[i].groups) for i in idx])
        _, lo, hi = bootstrap_eer_ci(y, s, g, n_boot=n_boot, seed=seed)
        halves.append(100.0 * (hi - lo) / 2.0)
    return float(np.mean(halves))


def fit_group(
    lists: list[CVList],
    names: list[str],
    norm: str,
    methods: tuple[str, ...] = METHODS,
    step: float = GRID_STEP,
    seed: int = 0,
    rho_max: float = RHO_MAX,
    n_boot: int = 500,
) -> dict:
    singles = single_system_eers(lists, norm)
    overall = [float(np.mean(list(s.values()))) for s in singles]
    best = int(np.argmin(overall))
    div = diversity(lists, names)
    rho = div.pop("_mean")

    kept = list(range(len(names)))
    current, table = _best_nested(lists, kept, norm, methods, step, seed)
    pruning = []
    for j in [j for j in kept if j != best and rho[best, j] > rho_max]:
        without = [i for i in kept if i != j]
        alt, alt_table = _best_nested(lists, without, norm, methods, step, seed)
        keep = current.overall < alt.overall
        pruning.append(
            {
                "system": names[j],
                "rho_to_best": _r(rho[best, j]),
                "cv_with": _r(current.overall),
                "cv_without": _r(alt.overall),
                "kept": bool(keep),
            }
        )
        if not keep:
            kept, current, table = without, alt, alt_table

    sub = subset(lists, kept)
    if current.method == "single":
        weights, stats = np.ones(1), None
    else:
        fit = fit_weights(sub, current.method, norm, step, seed)
        weights, stats = fit.weights, fit.stats

    best_fused = [_single(tl, norm) for tl in subset(lists, [best])]
    half = _ci_half_width(subset(lists, [best]), best_fused, n_boot, seed)
    margin = overall[best] - current.overall
    accepted = bool(margin > half)
    return {
        "conditions": sorted({tl.condition for tl in lists}),
        "systems": [names[i] for i in kept],
        "weights": {names[i]: round(float(w), 4) for i, w in zip(kept, weights, strict=True)},
        "method": current.method,
        "norm": norm,
        "norm_stats": (
            None
            if stats is None
            else {
                names[i]: {"mean": float(m), "std": float(s)}
                for i, m, s in zip(kept, stats.mean, stats.std, strict=True)
            }
        ),
        "fold_weights": {str(k): v for k, v in current.fold_weights.items()},
        "cv": {
            "single": {
                n: {**{c: _r(v) for c, v in s.items()}, "overall": _r(o)}
                for n, s, o in zip(names, singles, overall, strict=True)
            },
            "nested_fusion": table,
            "selected_nested": {
                **{c: _r(v) for c, v in current.conditions.items()},
                "overall": _r(current.overall),
            },
        },
        "diversity": div,
        "pruning": pruning,
        "acceptance": _acceptance(names[best], overall[best], half, current.overall, accepted),
    }


def _acceptance(best: str, best_eer: float, half: float, fused_eer: float, ok: bool) -> dict:
    return {
        "best_single": best,
        "best_single_overall": _r(best_eer),
        "best_single_ci_half_width": _r(half),
        "fused_overall_nested": _r(fused_eer),
        "improvement": _r(best_eer - fused_eer),
        "accepted": ok,
        "recommendation": (
            "use the fused system"
            if ok
            else f"fusion does not beat {best} by more than its CI half-width; submit {best} alone"
        ),
    }


def fit_fusion(
    lists: list[CVList], names: list[str], norm: str, per_condition: bool = False, **kw
) -> dict[str, dict]:
    """Fitted groups keyed by "all" or by "heard"/"unheard"."""
    if not per_condition:
        return {"all": fit_group(lists, names, norm, **kw)}
    heard = [tl for tl in lists if tl.condition in HEARD_CONDITIONS]
    unheard = [tl for tl in lists if tl.condition in UNHEARD_CONDITIONS]
    if not heard:
        raise ValueError("per-condition fusion needs heard (English) local-CV lists")
    out = {"heard": fit_group(heard, names, norm, **kw)}
    if unheard:
        out["unheard"] = {**fit_group(unheard, names, norm, **kw), "source": "unheard-proxy lists"}
    else:
        out["unheard"] = {**out["heard"], "source": "heard lists (no unheard-proxy lists yet)"}
    return out


def group_for_lang(groups: dict[str, dict], lang: str) -> dict:
    return groups["all"] if "all" in groups else groups[HEARD[lang]]


def apply_to_dev(dev: pd.DataFrame, groups: dict[str, dict]) -> pd.DataFrame:
    """Fuse each dev list on its own with its group's systems and weights (row order kept)."""
    out = []
    for (track, lang), g in dev.groupby(["track", "lang"], sort=False):
        grp = group_for_lang(groups, lang)
        names = grp["systems"]
        if grp["method"] == "single":  # one system: its own similarities, no list statistics
            sims = g[names[0]].to_numpy(dtype=np.float64)
        else:
            sims = _fuse_dev_list(g, grp)
        out.append(
            pd.DataFrame(
                {"track": track, "lang": lang, "pair_id": g.pair_id.to_numpy(), "similarity": sims}
            )
        )
    return pd.concat(out, ignore_index=True)


def _fuse_dev_list(g: pd.DataFrame, grp: dict) -> np.ndarray:
    names = grp["systems"]
    w = [grp["weights"][n] for n in names]
    stats = None
    if grp["norm_stats"] is not None:
        ns = grp["norm_stats"]
        stats = NormStats(
            mean=np.array([ns[n]["mean"] for n in names]),
            std=np.array([ns[n]["std"] for n in names]),
        )
    return fuse(g[names].to_numpy(dtype=np.float64), w, grp["norm"], stats)
