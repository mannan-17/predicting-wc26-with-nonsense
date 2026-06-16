"""Monte Carlo for M5 with R=2026 random brains (the WC year), on Apple GPU (MPS).

Each draw s: torch.manual_seed(s) then re-randomise ALL weights via the model's
own init -> a different random brain, reproducible on the same device.
Architecture fixed (Qwen2.5-0.5B); only the weight VALUES change with the seed.

Runs on MPS (much faster than CPU). Build the model once, re-init in place per
brain, one batched forward over all 48 names (last real token only). Writes the
2026-sample mean as M5's cached score and prints a convergence/stability report,
plus a live per-brain rate/ETA.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from config import OUT
from harness import Context
from model_llm_random import TARGET, MODEL

R = 2026
SEED_BASE = 2026          # fixed RNG base for reproducibility
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

ctx = Context.build()
names = ctx.teams
n = len(names)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
cfg = AutoConfig.from_pretrained(MODEL)
target_ids = tok(TARGET, add_special_tokens=False)["input_ids"]

enc = tok(names, padding=True, return_tensors="pt")
tokcount = enc["attention_mask"].sum(1).numpy()          # keep a CPU copy for the report
input_ids = enc["input_ids"].to(DEV)
attn = enc["attention_mask"].to(DEV)
last_idx = (enc["attention_mask"].sum(1) - 1).to(DEV)
rows = torch.arange(n, device=DEV)

torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(cfg).float().to(DEV).eval()   # built once
print(f"device={DEV}; model built", flush=True)

mat = np.zeros((R, n), dtype=np.float32)
print(f"starting {R}-brain sweep (live rate below)", flush=True)
t0 = time.time()
with torch.no_grad():
    for s in range(R):
        torch.manual_seed(SEED_BASE + s)
        model.apply(model._init_weights)                 # fresh random brain #s
        base = model.model(input_ids=input_ids, attention_mask=attn).last_hidden_state
        logits = model.lm_head(base[rows, last_idx])     # last-token logits only
        mat[s] = F.softmax(logits.float(), dim=-1)[:, target_ids].mean(dim=1).cpu().numpy()
        if (s + 1) % 25 == 0:
            el = time.time() - t0
            rate = el / (s + 1)
            print(f"  {s + 1:>4}/{R}   {rate:.3f}s/brain   elapsed {el / 60:.1f}m   "
                  f"ETA {rate * (R - s - 1) / 60:.1f}m", flush=True)

mean = mat.mean(0)
norm = mean / mean.sum()
(OUT / "model_scores").mkdir(parents=True, exist_ok=True)
pd.Series(norm, index=names, name="score").to_csv(OUT / "model_scores" / "M5_llm_random.csv")

order = np.argsort(-mean)
ranks = (-mat).argsort(1).argsort(1)                     # per-brain rank (0 = its champion)
rank_std = ranks.std(0)
top1 = Counter(names[i] for i in mat.argmax(1))
cummean = np.cumsum(mat, 0) / np.arange(1, R + 1)[:, None]
run_top = [names[i] for i in cummean.argmax(1)]
flips = sum(run_top[k] != run_top[k - 1] for k in range(1, R))
corr = float(np.corrcoef(mean, tokcount)[0, 1])

print(f"\n=== Monte Carlo over {R} random brains (M5, {DEV}) ===")
print("converged top-5 (mean P_winner-phrase):", [(names[i], round(float(mean[i]), 7)) for i in order[:5]])
print("each brain's #1, most common     :", top1.most_common(5))
print(f"median per-team rank wobble      : +/-{np.median(rank_std):.1f} of {n} positions between brains")
print(f"running top-team changes         : {flips}x over {R} brains (final: {run_top[-1]})")
print(f"corr(converged mean, name token-count): {corr:+.2f}")
print(f"\nwrote M5 cache: {OUT / 'model_scores' / 'M5_llm_random.csv'}")
