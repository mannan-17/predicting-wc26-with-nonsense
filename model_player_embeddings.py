"""Model 5 — player-name embeddings (raw proximity, no subtraction).

Embed every player's (accented) name, average per squad into a unit 'squad
centroid', and score each team by RAW cosine similarity to the anchor text
"FIFA World Cup 2026 winners". No global-mean centering, no contrastive
anti-target — pure closeness, per your instruction.

We average several embedding backbones (your original "make 5-10 models and
average" instinct). Each backbone's cosines are turned into a sum-to-1
distribution by division (not subtraction) before averaging, so no single
backbone's cosine scale dominates.
"""
from __future__ import annotations

import numpy as np

from harness import Context, Scorer, WINNER_QUERY


class PlayerEmbeddingScorer(Scorer):
    name = "M1_players"

    BACKBONES = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "Qwen/Qwen3-Embedding-0.6B",
    ]

    def _names_by_team(self, ctx: Context) -> dict[str, list[str]]:
        df = ctx.squads.copy()
        first = df["First Name(s)"].fillna("").astype(str)
        last = df["Last Name(s)"].fillna("").astype(str)
        full = (first + " " + last).str.strip()
        full = full.where(full.str.len() > 0, df["Player Name"].astype(str))
        df = df.assign(_full=full)
        return {t: g["_full"].tolist() for t, g in df.groupby("Team")}

    def _one_backbone(self, model_name, names_by_team, order, device):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=device)

        def embed(texts):
            return model.encode(texts, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

        # squad centroid = mean of the squad's unit name-vectors, renormalized
        C = np.vstack([embed(names_by_team[t]).mean(axis=0) for t in order])
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9

        tgt = embed(WINNER_QUERY).mean(axis=0)
        tgt /= np.linalg.norm(tgt) + 1e-9

        raw = C @ tgt                       # raw cosine to "WC 2026 winners"
        raw = np.clip(raw, 0.0, None)
        s = raw.sum()                       # sum-to-1 by division (no subtraction)
        dist = raw / s if s > 0 else np.full(len(order), 1.0 / len(order))
        return dict(zip(order, dist))

    def score(self, ctx: Context) -> dict[str, float]:
        names = self._names_by_team(ctx)
        per_backbone = []
        for mn in self.BACKBONES:
            try:
                per_backbone.append(self._one_backbone(mn, names, ctx.teams, ctx.device))
                print(f"  [M1]backbone OK: {mn}")
            except Exception as e:
                print(f"  [M1]backbone SKIPPED ({mn}): {type(e).__name__}: {e}")
        if not per_backbone:
            raise RuntimeError("model 5: every backbone failed")
        # average the per-backbone distributions (averaging, not subtraction)
        return {t: float(np.mean([d[t] for d in per_backbone])) for t in ctx.teams}
