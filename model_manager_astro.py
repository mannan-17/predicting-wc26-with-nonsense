"""Model 4 (M4) — manager astrology (multi-wheel).

Original M4 bucketed managers into just 12 sun signs, so every coach sharing a
sign got an identical score -> big ties. This version gives each manager a
richer astrological fingerprint across SEVEN wheels and scores every dimension
by how often the 22 World Cup-winning coaches share that trait:

  * Sun sign        (12)   - the classic
  * Element         (Fire/Earth/Air/Water)
  * Modality        (Cardinal/Fixed/Mutable)
  * Polarity        (Positive/Negative)
  * Decan           (which 10-degree third of the sign - varies by DAY)
  * Chinese animal  (from birth YEAR)
  * Chinese element (from birth YEAR)

The decan + Chinese wheels vary *within* a sun sign, so two Pisces coaches now
get different scores -> ties dissolve through more astrology, no smoothing math.

Score(team) = mean over the seven wheels of (champion coaches sharing that
trait / 22). Scaloni's 2022 title is included (no leave-one-out). Data: the
coach birthdates already in data/managers.json (current 48 + 22 winners).
"""
from __future__ import annotations

import json
import re
from collections import Counter

from config import DATA
from harness import Context, Scorer

_SIGN_CUTS = [(119, "Capricorn"), (218, "Aquarius"), (320, "Pisces"), (419, "Aries"),
              (520, "Taurus"), (620, "Gemini"), (722, "Cancer"), (822, "Leo"),
              (922, "Virgo"), (1022, "Libra"), (1121, "Scorpio"), (1221, "Sagittarius")]
_ELEMENT = {"Aries": "Fire", "Leo": "Fire", "Sagittarius": "Fire",
            "Taurus": "Earth", "Virgo": "Earth", "Capricorn": "Earth",
            "Gemini": "Air", "Libra": "Air", "Aquarius": "Air",
            "Cancer": "Water", "Scorpio": "Water", "Pisces": "Water"}
_MODALITY = {"Aries": "Cardinal", "Cancer": "Cardinal", "Libra": "Cardinal", "Capricorn": "Cardinal",
             "Taurus": "Fixed", "Leo": "Fixed", "Scorpio": "Fixed", "Aquarius": "Fixed",
             "Gemini": "Mutable", "Virgo": "Mutable", "Sagittarius": "Mutable", "Pisces": "Mutable"}
_POLARITY = {"Fire": "Positive", "Air": "Positive", "Earth": "Negative", "Water": "Negative"}
_CN_ANIMAL = ["Monkey", "Rooster", "Dog", "Pig", "Rat", "Ox",
              "Tiger", "Rabbit", "Dragon", "Snake", "Horse", "Goat"]      # year % 12
_CN_ELEMENT = {0: "Metal", 1: "Metal", 2: "Water", 3: "Water", 4: "Wood",
               5: "Wood", 6: "Fire", 7: "Fire", 8: "Earth", 9: "Earth"}    # year % 10
_CUM = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]            # days before month
_SIGN_START = {"Aries": (3, 21), "Taurus": (4, 20), "Gemini": (5, 21), "Cancer": (6, 21),
               "Leo": (7, 23), "Virgo": (8, 23), "Libra": (9, 23), "Scorpio": (10, 23),
               "Sagittarius": (11, 22), "Capricorn": (12, 22), "Aquarius": (1, 20), "Pisces": (2, 19)}


def _doy(m, d):
    return _CUM[m - 1] + d


def _sun(m, d):
    md = m * 100 + d
    for cut, s in _SIGN_CUTS:
        if md <= cut:
            return s
    return "Capricorn"


def _wheels(year, m, d) -> dict[str, str]:
    sign = _sun(m, d)
    elem = _ELEMENT[sign]
    delta = (_doy(m, d) - _doy(*_SIGN_START[sign])) % 365
    return {
        "sign": sign,
        "element": elem,
        "modality": _MODALITY[sign],
        "polarity": _POLARITY[elem],
        "decan": f"{sign}-{min(2, delta // 10) + 1}",
        "cn_animal": _CN_ANIMAL[year % 12],
        "cn_element": _CN_ELEMENT[year % 10],
    }


def _parse(dob: str):
    mt = re.match(r"^[+-](\d{4})-(\d{2})-(\d{2})", dob or "")
    if not mt:
        return None
    y, m, d = int(mt.group(1)), int(mt.group(2)), int(mt.group(3))
    return None if (m == 0 or d == 0) else (y, m, d)


class ManagerAstroScorer(Scorer):
    name = "M4_astro"

    def score(self, ctx: Context) -> dict[str, float]:
        data = json.loads((DATA / "managers.json").read_text())
        total = data["total_titles"]

        # champion frequency for every trait on every wheel
        freq: dict[str, Counter] = {k: Counter() for k in
                                    ("sign", "element", "modality", "polarity",
                                     "decan", "cn_animal", "cn_element")}
        for w in data["winners"]:
            ymd = _parse(w.get("dob"))
            if not ymd:
                continue
            for wheel, val in _wheels(*ymd).items():
                freq[wheel][val] += 1

        wheels = list(freq)
        out = {}
        for t in ctx.teams:
            info = data["current"].get(ctx.code[t])
            ymd = _parse(info.get("dob")) if info else None
            if not ymd:
                continue
            w = _wheels(*ymd)
            out[t] = sum(freq[k][w[k]] / total for k in wheels) / len(wheels)
        return out
