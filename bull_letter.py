"""Joshua-Bull-style analysis: is there a 'magic' surname initial among World
Cup-winning managers, or is any over-represented letter just chance?

Bull (FPL winner, Oxford maths) noticed a letter looked 'best' among managers,
then used Monte Carlo to show such a peak is expected under randomness — the
classic look-elsewhere / multiple-comparisons effect. We replicate on the 22
WC-winning coaches (1930-2022).
"""
from __future__ import annotations

import json
import re
import string
from collections import Counter

import numpy as np

# 22 World Cup titles -> winning coach's SURNAME initial.
# (Pozzo counts twice; "del Bosque" filed under D, "López Fontana" under L.)
WINNERS = {
    "1930 Suppici": "S", "1934 Pozzo": "P", "1938 Pozzo": "P", "1950 López Fontana": "L",
    "1954 Herberger": "H", "1958 Feola": "F", "1962 Moreira": "M", "1966 Ramsey": "R",
    "1970 Zagallo": "Z", "1974 Schön": "S", "1978 Menotti": "M", "1982 Bearzot": "B",
    "1986 Bilardo": "B", "1990 Beckenbauer": "B", "1994 Parreira": "P", "1998 Jacquet": "J",
    "2002 Scolari": "S", "2006 Lippi": "L", "2010 del Bosque": "D", "2014 Löw": "L",
    "2018 Deschamps": "D", "2022 Scaloni": "S",
}


def surname_initial(name: str) -> str:
    name = re.sub(r"\(.*?\)", "", name).strip()      # drop "(footballer, born 1961)"
    toks = name.split()
    return toks[-1][0].upper() if toks else "?"


def main():
    obs = Counter(WINNERS.values())
    n = sum(obs.values())
    top_letter, top_count = obs.most_common(1)[0]
    d_count = obs.get("D", 0)

    print(f"WC-winning managers: {n} titles")
    print("surname-initial counts:", dict(obs.most_common()))
    print(f"  most common initial : {top_letter}  ({top_count}/{n} = {top_count/n:.0%})")
    print(f"  letter D            : {d_count}/{n} = {d_count/n:.0%}")

    # baseline: surname-initial distribution of the 48 CURRENT WC26 managers
    cur = [v["coach"] for v in json.load(open("data/managers.json"))["current"].values()]
    base = Counter(surname_initial(c) for c in cur)
    print("\nbaseline (48 current managers) top initials:", dict(base.most_common(5)))

    alpha = list(string.ascii_uppercase)
    p = np.array([base.get(l, 0) for l in alpha], float)
    p /= p.sum()

    # Monte Carlo: draw n random managers' initials from the baseline, many times
    rng = np.random.default_rng(20260616)
    N = 200_000
    sims = rng.choice(26, size=(N, n), p=p)
    counts = np.zeros((N, 26), int)
    for i in range(n):
        counts[np.arange(N), sims[:, i]] += 1
    max_per_sim = counts.max(axis=1)
    d_per_sim = counts[:, ord("D") - 65]

    print(f"\nMonte Carlo ({N:,} random 22-manager worlds, null = random managers):")
    print(f"  expected most-common-letter count : {max_per_sim.mean():.2f}")
    print(f"  P(some letter appears >= {top_count}) : {(max_per_sim >= top_count).mean():.1%}")
    print(f"  P(D appears >= its real {d_count})      : {(d_per_sim >= d_count).mean():.1%}")
    print(f"  P(D ties or leads as most common)  : {(d_per_sim >= max_per_sim).mean():.1%}")


if __name__ == "__main__":
    main()
