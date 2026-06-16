"""Entry point: build the ensemble, run it, print + save results.

    python run.py                      # Borda fusion, cached models
    python run.py --fusion rrf         # try reciprocal-rank fusion
    python run.py --only M5_llm_random # recompute one model, reuse cached rest
    python run.py --fresh              # recompute every model from scratch

Per-model scores are cached in outputs/model_scores/, so swapping fusion or
adding a model never re-runs the slow CLAP anthem model unless you ask.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import ANTHEMS, DATA, OUT
from harness import Context, Ensemble, fuse
from model_benford import BenfordScorer
from model_flag_clip import FlagClipScorer
from model_llm_random import RandomLlmScorer
from model_player_embeddings import PlayerEmbeddingScorer

AUDIO_EXTS = (".ogg", ".oga", ".mp3", ".wav", ".flac", ".m4a")


def has_anthem_audio() -> bool:
    return any(p.suffix.lower() in AUDIO_EXTS for p in ANTHEMS.glob("*"))


def build_scorers():
    scorers = [PlayerEmbeddingScorer(), FlagClipScorer(), BenfordScorer(), RandomLlmScorer()]
    if has_anthem_audio():
        from model_anthem_clap import AnthemClapScorer
        scorers.append(AnthemClapScorer())
    else:
        print("[run] no anthem audio in data/anthems/ -> M3 skipped")
    return scorers


def chart(df, path, fusion, top=48):
    sub = df["ensemble"].head(top)[::-1]
    plt.figure(figsize=(9, 13))
    plt.barh(sub.index, sub.values * 100, color="#3b7dd8")
    plt.xlabel("Ensemble share (%)")
    plt.yticks(fontsize=7)
    plt.title(f"FIFA World Cup 2026 — Ensemble Prediction (all 48, {len(df.columns) - 1} models, {fusion})")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion", default="borda", choices=["mean", "borda", "rrf"])
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--only", default="", help="comma-separated model names to recompute")
    ap.add_argument("--fresh", action="store_true", help="recompute all models, ignore cache")
    args = ap.parse_args()

    ctx = Context.build()
    print(f"[run] {len(ctx.teams)} teams, device={ctx.device}, fusion={args.fusion}")

    ens = Ensemble(build_scorers(), fusion=args.fusion, rrf_k=args.rrf_k,
                   only=[x for x in args.only.split(",") if x], fresh=args.fresh)
    df = ens.run(ctx)
    df.to_csv(OUT / "scores.csv")
    chart(df, OUT / "ensemble_top.png", args.fusion)

    # free side-by-side: all three fusions on the same cached score matrix
    models = [c for c in df.columns if c != "ensemble"]
    sm = df[models]
    print("\nfusion comparison (top 4):")
    for meth in ["mean", "borda", "rrf"]:
        e = fuse(sm, meth, args.rrf_k).sort_values(ascending=False)
        print(f"  {meth:<6}: " + ", ".join(f"{t} {v * 100:.1f}%" for t, v in e.head(4).items()))

    print(Ensemble.report(df, top=4, fusion=args.fusion))
    print(f"\nsaved: {OUT / 'scores.csv'}  and  {OUT / 'ensemble_top.png'}")


if __name__ == "__main__":
    main()
