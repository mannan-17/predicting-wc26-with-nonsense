# Predicting the FIFA World Cup 2026 with Nonsense 🏆🔮

A deliberately **cursed** World Cup 2026 winner predictor. Every model forecasts the
champion from a signal with **zero causal connection to football** — the *sound* of
player names, the *colours* of flags, the *audio* of national anthems, a *forensic-accounting
law*, and an **untrained neural network**. The models are fused by **rank (Borda)**, so each
absurd signal casts exactly one equal vote.

Inspired by **Joshua Bull** — the Fantasy Premier League champion & Oxford mathematician who
"predicted" results from managers' surname initials (he found *'D'*) and then Monte-Carlo'd the
joke to show it was noise. This project is that spirit, taken much too far.

> ⚠️ **This is satire.** None of these models has any predictive validity whatsoever. Do not bet
> on Switzerland because its anthem is faintly Benford-compliant.

## The current cursed verdict

| Rank | Team | Ensemble share |
|-----:|------|---------------:|
| 1 | 🇨🇭 Switzerland | 3.23% |
| 2 | 🇧🇷 Brazil | 3.14% |
| 3 | 🇧🇪 Belgium | 2.89% |
| 4 | 🇵🇦 Panama | 2.82% |

A perfectly uniform field would be 2.08% — so the spread is razor-thin. **That flatness is the
punchline**, not a bug.

![Ensemble top teams](outputs/ensemble_top.png)

## The five models

Each model returns a per-team score; the harness normalizes it (divide-by-sum, **no
subtraction**) and the ensemble combines the models by rank.

| | Model | Cursed thesis | How |
|---|-------|---------------|-----|
| **M1** | Player-name embeddings | Squads whose *names* sit near "FIFA World Cup 2026 winners" are destined | Mean of 3 sentence-transformer backbones; squad centroid · cosine to the anchor phrase |
| **M2** | Flag-CLIP | The flag that *looks* most like champions wins | CLIP (ViT-B/32) cosine of each flag image to the text "FIFA World Cup 2026 winners" |
| **M3** | Anthem vs *Dai Dai* | The anthem that *sounds* most like the WC song wins | CLAP audio↔audio cosine of each national anthem to the 2026 song |
| **M4** | Benford's Law | Squads whose caps obey the law of leading digits are "statistically honest" | Mean Benford-likelihood of the leading digit of each player's caps |
| **M5** | Random-weight LLM | A brain that learned *nothing* can't be biased | Untrained Qwen2.5-0.5B arch; `P("champion")` after the bare country name, averaged over **2026 random initializations** |

*(A sixth model — manager astrology — was built, debated, and dropped once it flattened out. See the writeup / commit history.)*

## Why the fusion is provably fair

Models are combined with **Borda count**: each model only contributes a *ranking* (1st…48th),
never its raw magnitudes. So a model that assigns dramatic scores has no more pull than a flat
one — every model spends an identical **1,128 rank-points**, and multiplying any model's scores
by a million leaves the result **identical**. (`mean` and `rrf` fusion are also available.)

## Two punchlines worth the build

1. **The random brain says nothing — provably.** Monte-Carlo'ing M5 over **2026 random
   initializations**, the per-team scores converge to ~uniform. A faint name-length correlation
   at 50 brains (−0.26) collapsed to **+0.01** at 2026: the harder we sampled, the more the
   "signal" evaporated. Exactly Bull's lesson.
2. **The whole ensemble is a rigorous shrug.** Strip out every spurious signal fairly and you get
   a near-tie — which is the honest answer when your features are all noise.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py                 # Borda fusion (default)
python run.py --fusion rrf    # reciprocal-rank fusion
python run.py --only M2_flags # recompute one model, reuse cached rest
```

Per-model scores are cached in `outputs/model_scores/` so re-fusion is instant.

## Regenerating the data (not committed — licensing)

The repo ships **code + derived results only**. The raw inputs are excluded (copyright / Kaggle
license / 152 MB of audio). To rebuild them:

- **Squads** — download `SquadLists.csv` from the Kaggle dataset
  [`cabcon/fifa-world-cup-2026-squad-lists-all-48-teams`](https://www.kaggle.com/datasets/cabcon/fifa-world-cup-2026-squad-lists-all-48-teams) → `data/`
- **Flags** — auto-downloaded from flagcdn on first run of M2
- **Anthems** — `python prep_anthems_wikidata.py` (Wikidata → Wikimedia Commons, public domain)
- **Managers** (for the dormant astrology model) — `python prep_managers.py`
- **WC song** — supply your own clip at `data/songs/daidai.*` (copyrighted; **not** included).
  M3/M5 read it locally and keep only the embedding.

## License

Code: MIT. Data is **not** redistributed here — see each source's own license.
