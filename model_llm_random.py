"""Model 5 (M5) — random-weight LLM oracle.

The user's worry about an LLM model: a *trained* LLM asked to predict the winner
just leaks football knowledge (Argentina/Brazil hype, the 2022 result). The fix
here is total: **randomize the weights.** An untrained transformer has zero
learned knowledge, so leakage is impossible by construction — it's a fixed
pseudo-random function of the input string (an LLM-as-oracle, a random-feature
projection in the reservoir/NNGP sense).

Mechanics:
  * Load only the HF architecture *config* + tokenizer (no multi-GB checkpoint),
    then build the model with random weights via `from_config` after a seed.
  * Feed the bare country name (nothing to anonymize — the net knows nothing).
  * Read a scalar from the forward pass: the probability the random model would
    emit the token " champion" right after the name (softmax over the vocab at
    the last position). Deterministic given the seed.
  * Average over R seeds (re-initialising each time) — a Monte Carlo over random
    brains.

No checkpoint download, fully reproducible, provably leak-free.
"""
from __future__ import annotations

import gc

from harness import Context, Scorer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # architecture only; weights are randomised
SEEDS = [0, 1, 2, 3, 4]                # R random brains, averaged
TARGET = " FIFA World Cup 2026 winners"   # same anchor phrase as M1-M3


class RandomLlmScorer(Scorer):
    name = "M5_llm_random"

    def score(self, ctx: Context) -> dict[str, float]:
        import torch
        import torch.nn.functional as F
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL)          # config+tokenizer only,
        cfg = AutoConfig.from_pretrained(MODEL)             # NOT the pretrained weights
        target_ids = tok(TARGET, add_special_tokens=False)["input_ids"]

        names = ctx.teams
        print(f"  [M5] random-weight {MODEL.split('/')[-1]}; "
              f"example input='{names[0]}' (bare name, no football context); R={len(SEEDS)} seeds")

        # pre-tokenize each country name once
        enc = {t: tok(t, return_tensors="pt") for t in names}
        accum = {t: 0.0 for t in names}

        for seed in SEEDS:
            torch.manual_seed(seed)
            model = AutoModelForCausalLM.from_config(cfg)   # random init
            model.eval()
            with torch.no_grad():
                for t in names:
                    logits = model(**enc[t]).logits[0, -1]
                    accum[t] += F.softmax(logits, dim=-1)[target_ids].mean().item()
            del model
            gc.collect()

        return {t: accum[t] / len(SEEDS) for t in names}     # mean P("champion")
