"""The ensemble harness.

Every model is a `Scorer`: it takes the shared `Context` and returns a
dict of {team_name: raw_score}. Each model is anchored on its own distinct
signal (proximity to "FIFA World Cup 2026 winners" for M1/M2/M3; manager
sun-sign win-rate for M4).

Pipeline:
    1. each model -> raw per-team scores -> normalized (divide-by-sum) and
       CACHED to outputs/model_scores/<name>.csv (so slow models like the CLAP
       anthem model don't recompute when you only add a model or change fusion)
    2. fuse the per-model scores into one ensemble distribution. Default is
       BORDA (average rank) so every model contributes equally regardless of
       how peaky its scores are -- no single loud model can dictate.
    3. rank, take top 4.

Fusion methods (see `fuse`): mean | borda | rrf.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import OUT
import teams as teams_mod

# The shared anchor for the embedding/audio models (M1/M2/M3).
WINNER_QUERY = ["FIFA World Cup 2026 winners"]


@dataclass
class Context:
    squads: pd.DataFrame
    teams: list[str]
    code: dict[str, str]
    device: str

    @classmethod
    def build(cls) -> "Context":
        from config import get_device

        df = teams_mod.load_squads()
        return cls(
            squads=df,
            teams=teams_mod.team_list(df),
            code=teams_mod.team_code_map(df),
            device=get_device(),
        )


class Scorer:
    """Base class for a model. Subclass and implement `score`."""

    name: str = "scorer"

    def score(self, ctx: Context) -> dict[str, float]:
        raise NotImplementedError


def _normalize(raw: dict[str, float], order: list[str]) -> np.ndarray:
    """Raw per-team scores -> a sum-to-1 distribution, by DIVISION only
    (no mean-subtraction / no contrastive subtraction). Missing -> neutral."""
    x = np.array([raw.get(t, np.nan) for t in order], dtype=float)
    if np.isnan(x).any():
        fill = np.nanmean(x) if not np.isnan(x).all() else 0.0
        x = np.where(np.isnan(x), fill, x)
    x = np.clip(x, 0.0, None)
    s = x.sum()
    return x / s if s > 0 else np.full(len(x), 1.0 / len(x))


def fuse(scores: pd.DataFrame, method: str = "borda", rrf_k: int = 60) -> pd.Series:
    """Combine per-model normalized scores (one column per model) into one
    ensemble distribution (sums to 1).

    mean  : average the normalized scores. Scale-SENSITIVE -- a peaky model
            (e.g. M4 astrology, 0..5/22) dominates flat ones. The old default.
    borda : average rank. Each model ranks the 48 teams; points = N - rank.
            Every model AND every rank position weighted equally -> no
            dictatorship. (Recommended.)
    rrf   : reciprocal rank fusion, sum 1/(k + rank). Rank-based but top-heavy.
    """
    models = list(scores.columns)
    n = len(scores)
    if method == "mean":
        ens = scores.mean(axis=1)
    elif method == "borda":
        ens = sum(n - scores[m].rank(ascending=False, method="average") for m in models)
    elif method == "rrf":
        ens = sum(1.0 / (rrf_k + scores[m].rank(ascending=False, method="average")) for m in models)
    else:
        raise ValueError(f"unknown fusion '{method}'")
    return ens / ens.sum()


class Ensemble:
    def __init__(self, scorers: list[Scorer], fusion: str = "borda",
                 rrf_k: int = 60, only=None, fresh: bool = False):
        self.scorers = scorers
        self.fusion = fusion
        self.rrf_k = rrf_k
        self.only = set(only or [])     # model names to force-recompute
        self.fresh = fresh              # recompute everything, ignore cache

    def _model_scores(self, ctx: Context) -> pd.DataFrame:
        """Per-model normalized scores, using outputs/model_scores/<name>.csv
        as a cache. A model is recomputed if --fresh, if it's in --only, or if
        it has no cache yet; otherwise it's loaded (and that's logged)."""
        cache = OUT / "model_scores"
        cache.mkdir(parents=True, exist_ok=True)
        cols = {}
        for s in self.scorers:
            cf = cache / f"{s.name}.csv"
            if self.fresh or s.name in self.only or not cf.exists():
                norm = _normalize(s.score(ctx), ctx.teams)
                pd.Series(norm, index=ctx.teams, name="score").to_csv(cf)
                print(f"  [cache] computed {s.name}")
            else:
                norm = pd.read_csv(cf, index_col=0)["score"].reindex(ctx.teams).to_numpy()
                print(f"  [cache] loaded   {s.name}")
            cols[s.name] = norm
        return pd.DataFrame(cols, index=ctx.teams)

    def run(self, ctx: Context) -> pd.DataFrame:
        scores = self._model_scores(ctx)
        df = scores.copy()
        df["ensemble"] = fuse(scores, self.fusion, self.rrf_k)
        return df.sort_values("ensemble", ascending=False)

    @staticmethod
    def report(df: pd.DataFrame, top: int = 4, fusion: str = "borda") -> str:
        model_cols = [c for c in df.columns if c != "ensemble"]
        lines = [f"\n{'=' * 60}", "  FIFA WORLD CUP 2026 — ENSEMBLE PREDICTION", f"{'=' * 60}"]
        lines.append(f"\nfusion: {fusion}   |   models: {', '.join(model_cols)}")
        lines.append(f"\nTOP {top} (ensemble share):")
        for i, (team, row) in enumerate(df.head(top).iterrows(), 1):
            driver = row[model_cols].idxmax()
            lines.append(f"  {i}. {team:<22} {row['ensemble'] * 100:5.2f}%   (top model: {driver})")
        lines.append("\nPer-model normalized score % (ensemble column = fused):")
        show = (df[model_cols + ["ensemble"]] * 100).round(2)
        lines.append(show.head(max(top, 10)).to_string())
        return "\n".join(lines)
