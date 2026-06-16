"""Fetch CORRECT national-anthem audio for all 48 teams via Wikidata.

The naive Commons text-search returned garbage (the Soviet anthem for Canada,
the Malvinas march for Argentina, a dissolved country's anthem for Colombia).
Instead we follow the authoritative chain:

    country  --P85 (anthem)-->  anthem work  --P51 (audio)-->  Commons file

One SPARQL query (so no rate-limit hammering), then polite throttled downloads.
Re-runnable: skips teams already present. Prints coverage + misses to backfill.
"""
from __future__ import annotations

import re
import time
import unicodedata

import requests

from config import ANTHEMS
from teams import load_squads, team_code_map, team_list

SPARQL = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "WC26-cursed-ensemble/0.2 (personal research; mannan.thakur@klydo.in)"}
AUDIO_EXTS = (".ogg", ".oga", ".mp3", ".wav", ".flac", ".opus")

QUERY = """
SELECT ?countryLabel ?audio WHERE {
  ?country wdt:P85 ?anthem .
  ?anthem wdt:P51 ?audio .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""

# FIFA code -> candidate Wikidata English labels (first match wins)
CANDIDATES = {
    "ALG": ["Algeria"], "ARG": ["Argentina"], "AUS": ["Australia"], "AUT": ["Austria"],
    "BEL": ["Belgium"], "BIH": ["Bosnia and Herzegovina"], "BRA": ["Brazil"], "CAN": ["Canada"],
    "CIV": ["Ivory Coast", "Côte d'Ivoire"], "COD": ["Democratic Republic of the Congo"],
    "COL": ["Colombia"], "CPV": ["Cape Verde", "Cabo Verde"], "CRO": ["Croatia"],
    "CUW": ["Curaçao", "Curacao"], "CZE": ["Czech Republic", "Czechia"], "ECU": ["Ecuador"],
    "EGY": ["Egypt"], "ENG": ["England", "United Kingdom"], "ESP": ["Spain"], "FRA": ["France"],
    "GER": ["Germany"], "GHA": ["Ghana"], "HAI": ["Haiti"], "IRN": ["Iran"], "IRQ": ["Iraq"],
    "JOR": ["Jordan"], "JPN": ["Japan"], "KOR": ["South Korea"], "KSA": ["Saudi Arabia"],
    "MAR": ["Morocco"], "MEX": ["Mexico"], "NED": ["Netherlands", "Kingdom of the Netherlands"],
    "NOR": ["Norway"], "NZL": ["New Zealand"], "PAN": ["Panama"], "PAR": ["Paraguay"],
    "POR": ["Portugal"], "QAT": ["Qatar"], "RSA": ["South Africa"], "SCO": ["Scotland"],
    "SEN": ["Senegal"], "SUI": ["Switzerland"], "SWE": ["Sweden"], "TUN": ["Tunisia"],
    "TUR": ["Turkey", "Türkiye"], "URU": ["Uruguay"],
    "USA": ["United States", "United States of America"], "UZB": ["Uzbekistan"],
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def fetch_rows() -> dict[str, list[str]]:
    r = requests.get(SPARQL, params={"query": QUERY, "format": "json"},
                     headers=UA, timeout=120)
    r.raise_for_status()
    by = {}
    for b in r.json()["results"]["bindings"]:
        lab = b.get("countryLabel", {}).get("value", "")
        url = b.get("audio", {}).get("value", "")
        if lab and url:
            by.setdefault(norm(lab), []).append(url)
    return by


def pick(urls: list[str]) -> str:
    urls = sorted(set(urls))
    inst = [u for u in urls if "instrument" in u.lower()]
    pool = inst or urls
    ogg = [u for u in pool if u.lower().endswith((".ogg", ".oga"))]
    return (ogg or pool)[0]


def main():
    df = load_squads()
    teams, code = team_list(df), team_code_map(df)
    by = fetch_rows()
    print(f"[wikidata] {sum(len(v) for v in by.values())} audio rows across {len(by)} countries")

    have, miss = [], []
    for t in teams:
        c = code[t]
        if any((ANTHEMS / f"{c}{e}").exists() for e in AUDIO_EXTS):
            have.append(c)
            continue
        url = None
        for cand in CANDIDATES.get(c, [t]):
            hit = by.get(norm(cand))
            if hit:
                url = pick(hit)
                break
        if not url:
            miss.append(c)
            continue
        fname = requests.utils.unquote(url.split("/")[-1])
        ext = next((e for e in AUDIO_EXTS if fname.lower().endswith(e)), ".ogg")
        try:
            data = requests.get(url, headers=UA, timeout=120).content
            (ANTHEMS / f"{c}{ext}").write_bytes(data)
            have.append(c)
            print(f"  {c:<4} <- {fname}")
            time.sleep(0.6)
        except Exception as e:
            print(f"  {c} download fail: {type(e).__name__}: {e}")
            miss.append(c)
    print(f"\n[wikidata] have {len(have)}/48  |  missing {len(miss)}: {miss}")


if __name__ == "__main__":
    main()
