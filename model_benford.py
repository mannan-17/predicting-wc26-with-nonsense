"""Model 4 (M4) — Benford's Law on player caps.

Benford's Law: across many natural number sets, the leading digit d occurs with
frequency P(d) = log10(1 + 1/d) — so 1 leads ~30.1% of the time, 9 only ~4.6%.
It's a real forensic-accounting tool for sniffing out "unnatural" numbers; here
we repurpose it as a destiny signal.

For each player we take the leading digit of their senior caps and score it by
that Benford probability; the team score is the average across the squad.
Squads whose caps are dominated by Benford-favoured leading digits (lots of
leading 1s) are "statistically natural/honest" and therefore destined;
Benford-violators choke.

Caps only (not goals), per spec. Uncapped players (caps == 0, no leading digit)
are excluded from the average.
"""
from __future__ import annotations

import math

from harness import Context, Scorer

# Benford expected frequency for leading digits 1..9
BENFORD = {d: math.log10(1 + 1 / d) for d in range(1, 10)}


class BenfordScorer(Scorer):
    name = "M4_benford"

    def score(self, ctx: Context) -> dict[str, float]:
        out = {}
        for team, g in ctx.squads.groupby("Team"):
            likes = []
            for caps in g["Caps"]:
                try:
                    c = int(caps)
                except (TypeError, ValueError):
                    continue
                if c < 1:
                    continue  # uncapped player has no leading digit
                likes.append(BENFORD[int(str(c)[0])])
            if likes:
                out[team] = sum(likes) / len(likes)
        return out
