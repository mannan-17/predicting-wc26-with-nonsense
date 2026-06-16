# FIFA World Cup 2026 — Multi-Model Ensemble Predictor

An ensemble that ranks all 48 teams for the 2026 FIFA World Cup by combining **five
independent models**, each built on a different signal — player-name embeddings, national-flag
imagery, anthem audio, a statistical regularity (Benford's law), and an untrained-network
baseline. Per-model rankings are fused with **Borda count**, so every model contributes one
equal vote.

The project is an experiment in **rank-fusing weak, heterogeneous signals**: how a fair fusion
rule behaves when its inputs carry little genuine predictive information, and how to combine
text, image, and audio models on a common footing.

## Results

| # | Team | Ensemble |
|--:|------|---------:|
| 1 | 🇵🇾 Paraguay | 3.03% |
| 2 | 🇨🇮 Côte d'Ivoire | 2.87% |
| 3 | 🇨🇭 Switzerland | 2.82% |
| 4 | 🇳🇱 Netherlands | 2.77% |

Full 48-team rankings for **every** model and the ensemble are on the project page:
**https://mannan-17.github.io/predicting-wc26-with-ensemble-modelling/**

![Ensemble rankings](outputs/ensemble_top.png)

## Models

| | Model | Signal | Method |
|---|---|---|---|
| **M1** | Player-name embeddings | squad names | Mean sentence-transformer embedding per squad; cosine similarity to "FIFA World Cup 2026 winners" |
| **M2** | Flag imagery (CLIP) | flag image | CLIP image–text cosine similarity to the same phrase |
| **M3** | Anthem audio (CLAP) | anthem recording | CLAP audio similarity to the official 2026 tournament song |
| **M4** | Benford's law | player caps | Closeness of the squad's leading-digit distribution to Benford's law |
| **M5** | Untrained-network baseline | country name | Mean token probability of "FIFA World Cup 2026 winners" from a random-weight transformer, averaged over 2,026 initializations |

## Fusion

Each model scores all 48 teams; scores are normalized and converted to a ranking. The ensemble
sums per-model ranks (**Borda count**), so a model's score *magnitude* is irrelevant — every
model carries equal weight (verified: scaling any model's scores by an arbitrary constant leaves
the ranking unchanged). Plain `mean` and reciprocal-rank (RRF) fusion are also available.

## On the M5 baseline

M5 is a deliberate **noise control**: a transformer with random weights cannot have learned
anything, so it provides a reference for "no signal." Averaged over 2,026 random initializations
its per-team scores converge to near-uniform — a useful check that the pipeline does not
manufacture structure where none exists. The baseline and the project's spirit follow Joshua Bull
(Fantasy Premier League champion and Oxford mathematician), whose deadpan Monte-Carlo demonstration
— "predicting" that managers whose surname starts with *D* would win the World Cup — showed that
such apparent patterns are statistical noise, not signal.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py                  # Borda fusion (default)
python run.py --fusion rrf     # alternative fusion
python run.py --only M2_flags  # recompute one model, reuse the cached rest
python build_page.py           # regenerate the results page
```

Per-model scores are cached in `outputs/model_scores/`, so re-fusion is instant.

## Reproducing the data

The repository ships **code and derived results only**; raw inputs are excluded (third-party
licensing and size). To rebuild them:

- **Squads** — Kaggle dataset [`cabcon/fifa-world-cup-2026-squad-lists-all-48-teams`](https://www.kaggle.com/datasets/cabcon/fifa-world-cup-2026-squad-lists-all-48-teams) → `data/SquadLists.csv`
- **Flags** — auto-downloaded from flagcdn on first run of M2
- **Anthems** — `python prep_anthems_wikidata.py` (Wikidata → Wikimedia Commons, public domain)
- **Tournament song** — supply your own clip at `data/songs/`; only the embedding is retained

## License

Code: MIT. Data is not redistributed; see each source's own license.
