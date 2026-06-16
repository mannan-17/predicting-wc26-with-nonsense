"""Monte Carlo study of M5 (the random-weight LLM oracle).

M5 averages P(" champion") over R random initialisations. With R=5 that's a
tiny sample. Here we run many random brains and ask:
  * Is the per-team score stable, or does each random brain crown a different
    'champion'? (rank instability across seeds)
  * Does the average CONVERGE to something as R grows — i.e. is there a fixed
    signal hiding under the noise? (running top-team, and whether the converged
    mean is explained by a trivial input property like name token-count)
"""
from __future__ import annotations

import gc
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from harness import Context
from model_llm_random import CHAMPION, MODEL

R = 50

ctx = Context.build()
names = ctx.teams
tok = AutoTokenizer.from_pretrained(MODEL)
cfg = AutoConfig.from_pretrained(MODEL)
champ_id = tok(CHAMPION, add_special_tokens=False)["input_ids"][0]
enc = {t: tok(t, return_tensors="pt") for t in names}
tokcount = np.array([enc[t]["input_ids"].shape[1] for t in names])

mat = np.zeros((R, len(names)))
for s in range(R):
    torch.manual_seed(s)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():
        for j, t in enumerate(names):
            mat[s, j] = F.softmax(model(**enc[t]).logits[0, -1], dim=-1)[champ_id].item()
    del model
    gc.collect()
    if (s + 1) % 10 == 0:
        print(f"  ...{s + 1}/{R} random brains")

mean = mat.mean(0)
order = np.argsort(-mean)
ranks = (-mat).argsort(1).argsort(1)          # per-seed rank, 0 = that brain's champion
rank_std = ranks.std(0)
top1 = Counter(names[i] for i in mat.argmax(1))
run_top = [names[np.argmax(mat[: k + 1].mean(0))] for k in range(R)]
flips = sum(run_top[k] != run_top[k - 1] for k in range(1, R))
corr = float(np.corrcoef(mean, tokcount)[0, 1])

print(f"\n=== Monte Carlo over {R} random brains ===")
print("converged top-5 (mean P_champion):", [(names[i], round(mean[i], 7)) for i in order[:5]])
print("most-often each brain's #1       :", top1.most_common(5))
print(f"median per-team rank wobble      : ±{np.median(rank_std):.1f} of 48 positions between brains")
print(f"running top-team flips           : {flips} times across {R} brains (final: {run_top[-1]})")
print(f"corr(converged mean, name token-count): {corr:+.2f}")
