"""Generate docs/index.html — a clean results showcase (per-model M1-M5 + the
ensemble) straight from outputs/scores.csv. Regenerate any time: python build_page.py
"""
from __future__ import annotations

import hashlib
import shutil

import pandas as pd

from config import OUT, ROOT
from teams import FIFA_TO_ISO2, load_squads, team_code_map

# display order + a one-line factual method per model
MODELS = [
    ("M1_players", "M1 · Player-name embeddings",
     "Mean sentence-transformer embedding of each squad, ranked by cosine similarity to “FIFA World Cup 2026 winners.”"),
    ("M2_flags", "M2 · Flag imagery (CLIP)",
     "Each national flag, ranked by CLIP image–text cosine similarity to “FIFA World Cup 2026 winners.”"),
    ("M3_anthem", "M3 · Anthem audio (CLAP)",
     "Each national anthem, ranked by CLAP audio similarity to the official 2026 World Cup song."),
    ("M4_benford", "M4 · Benford’s Law",
     "Squads ranked by how closely their players’ caps follow Benford’s leading-digit distribution."),
    ("M5_llm_random", "M5 · Untrained-network baseline",
     "Mean token probability of “FIFA World Cup 2026 winners” from a random-weight transformer after each country name, averaged over 2,026 initializations."),
]


def emoji(code: str) -> str:
    iso = FIFA_TO_ISO2.get(code, "")
    if iso == "gb-eng":
        return "🏴\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F"
    if iso == "gb-sct":
        return "🏴\U000E0067\U000E0062\U000E0073\U000E0063\U000E0074\U000E007F"
    if len(iso) == 2:
        return "".join(chr(0x1F1E6 + ord(c) - 97) for c in iso)
    return "🏳️"


def rows(series, code_of, n):
    out = []
    for i, (team, v) in enumerate(series.sort_values(ascending=False).head(n).items(), 1):
        out.append(f"<tr><td class='n'>{i}</td><td>{emoji(code_of[team])}&nbsp; {team}</td>"
                   f"<td class='r'>{v * 100:.2f}%</td></tr>")
    return "".join(out)


def main():
    df = pd.read_csv(OUT / "scores.csv", index_col=0)
    code_of = team_code_map(load_squads())
    n_models = len([c for c in df.columns if c != "ensemble"])
    chartver = hashlib.md5((OUT / "ensemble_top.png").read_bytes()).hexdigest()[:8]  # cache-bust

    cards = ""
    for col, label, desc in MODELS:
        if col not in df.columns:
            continue
        cards += (f'<div class="card"><h3>{label}</h3><p class="desc">{desc}</p>'
                  f'<table><tr><th>#</th><th>Team</th><th class="r">Score</th></tr>'
                  f'{rows(df[col], code_of, 48)}</table></div>')

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FIFA World Cup 2026 — Ensemble Prediction</title>
<style>
 :root {{ --bg:#0e1116; --card:#171c24; --ink:#e8edf4; --mut:#9aa7b8; --line:#2a323d; --accent:#3b7dd8; --gold:#e8b53b; }}
 *{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);
   font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}}
 .wrap{{max-width:900px;margin:0 auto;padding:48px 22px 80px}}
 h1{{font-size:2rem;margin:0 0 .25em}} .sub{{color:var(--mut);margin:0 0 1.4em}}
 h2{{font-size:1.25rem;margin:2.2em 0 .7em;border-bottom:1px solid var(--line);padding-bottom:.3em}}
 h3{{font-size:1rem;margin:0 0 .35em}} .desc{{color:var(--mut);font-size:.86rem;margin:0 0 .7em}}
 table{{width:100%;border-collapse:collapse}}
 th,td{{padding:7px 10px;border-bottom:1px solid #232b35;text-align:left}}
 th{{color:var(--mut);font-size:.72rem;text-transform:uppercase;letter-spacing:.05em}}
 td.r,th.r{{text-align:right;font-variant-numeric:tabular-nums}} td.n{{color:var(--mut);width:2em}}
 tr:last-child td{{border-bottom:none}}
 .hero{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin:.4em 0}}
 .hero table tr:first-child td{{font-size:1.05rem}}
 .hero td.medal{{font-size:1.1rem}}
 img{{width:100%;border-radius:12px;border:1px solid var(--line);margin:1em 0}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}}
 .card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px}}
 .meth{{color:var(--mut);font-size:.9rem}} .foot{{margin-top:46px;color:var(--mut);font-size:.85rem;
   border-top:1px solid var(--line);padding-top:16px}} a{{color:var(--accent)}}
</style></head><body><div class="wrap">

<h1>FIFA World Cup 2026 — Ensemble Prediction</h1>
<p class="sub">{n_models} independent models each rank all 48 teams from a different signal; their
rankings are combined by <b>Borda rank fusion</b>, with every model weighted equally.</p>

<h2>Ensemble result</h2>
<div class="hero"><table>
<tr><th>#</th><th>Team</th><th class="r">Ensemble score</th></tr>
{rows(df['ensemble'], code_of, 48)}
</table></div>
<img src="ensemble_top.png?v={chartver}" alt="Ensemble top teams">

<h2>Per-model rankings</h2>
<div class="grid">{cards}</div>

<h2>Method</h2>
<p class="meth">Each model outputs a score for all 48 teams; scores are normalized and converted to a
ranking. The ensemble sums the per-model ranks (Borda), so a model's score magnitude is irrelevant —
each contributes one equal vote. Fusion is also available as plain mean and reciprocal-rank (RRF).
Code: <a href="https://github.com/mannan-17/predicting-wc26-with-ensemble-modelling">github.com/mannan-17/predicting-wc26-with-ensemble-modelling</a>.</p>

<p class="meth"><b>Inspiration.</b> The untrained-network baseline and this project's approach follow
Joshua Bull (Fantasy Premier League champion and Oxford mathematician), whose deadpan Monte-Carlo
demonstration — "predicting" that managers whose surname starts with <i>D</i> would win the World
Cup — showed that such apparent patterns are statistical noise, not signal.</p>

<div class="foot">Generated from <code>outputs/scores.csv</code>. An experiment in rank-fusing unconventional signals.</div>
</div></body></html>"""

    (ROOT / "docs" / "index.html").write_text(html, encoding="utf-8")
    shutil.copy(OUT / "ensemble_top.png", ROOT / "docs" / "ensemble_top.png")
    print(f"wrote docs/index.html ({n_models} models)")


if __name__ == "__main__":
    main()
