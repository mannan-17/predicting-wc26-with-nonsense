"""Fetch real national-anthem audio for all 48 WC26 teams from Wikimedia
Commons (public-domain recordings, mostly instrumental military-band versions).

For each team we query the Commons API for audio files matching
"<country> national anthem" and download the best audio hit to
data/anthems/<FIFA_CODE>.<ext>. Re-runnable (skips teams already downloaded),
prefers files whose title says 'instrumental'. Prints coverage + misses so
gaps can be backfilled by hand.
"""
from __future__ import annotations

import requests

from config import ANTHEMS
from teams import load_squads, team_code_map, team_list

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "WC26-cursed-ensemble/0.1 (personal research)"}
AUDIO_EXTS = (".ogg", ".oga", ".mp3", ".wav", ".flac")

# FIFA code -> Commons search name (where the squad label differs from the
# common English country name).
QUERY_NAME = {
    "ENG": "United Kingdom", "SCO": "Scotland", "KOR": "South Korea",
    "IRN": "Iran", "TUR": "Turkey", "CIV": "Ivory Coast",
    "CZE": "Czech Republic", "CPV": "Cape Verde",
    "COD": "Democratic Republic of the Congo", "USA": "United States",
    "BIH": "Bosnia and Herzegovina", "CUW": "Curacao",
    "KSA": "Saudi Arabia", "NZL": "New Zealand", "RSA": "South Africa",
}


def search_audio(country: str) -> str | None:
    params = {
        "action": "query", "format": "json",
        "generator": "search",
        "gsrsearch": f"{country} national anthem",
        "gsrnamespace": "6", "gsrlimit": "20",
        "prop": "imageinfo", "iiprop": "url|mime",
    }
    r = requests.get(API, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    pages = (r.json().get("query") or {}).get("pages") or {}
    cands = []
    for p in pages.values():
        ii = (p.get("imageinfo") or [{}])[0]
        url = ii.get("url", "") or ""
        mime = ii.get("mime", "") or ""
        title = (p.get("title", "") or "").lower()
        if mime.startswith("audio") or url.lower().endswith(AUDIO_EXTS):
            score = ("instrumental" in title) * 2 + ("anthem" in title)
            cands.append((score, url))
    cands.sort(reverse=True)
    return cands[0][1] if cands else None


def main():
    df = load_squads()
    teams, code = team_list(df), team_code_map(df)
    have, miss = [], []
    for t in teams:
        c = code[t]
        if any((ANTHEMS / f"{c}{e}").exists() for e in AUDIO_EXTS):
            have.append(c)
            continue
        q = QUERY_NAME.get(c, t)
        try:
            url = search_audio(q)
        except Exception as e:
            print(f"  [commons] {c} ({q}) search error: {e}")
            url = None
        if not url:
            miss.append(f"{c}/{q}")
            continue
        raw_ext = next((e for e in AUDIO_EXTS if url.lower().endswith(e)), ".ogg")
        ext = ".ogg" if raw_ext == ".oga" else raw_ext
        try:
            data = requests.get(url, headers=HEADERS, timeout=90).content
            (ANTHEMS / f"{c}{ext}").write_bytes(data)
            have.append(c)
            print(f"  [commons] {c:<4} <- {url.split('/')[-1]}")
        except Exception as e:
            print(f"  [commons] {c} download fail: {e}")
            miss.append(f"{c}/{q}")
    print(f"\n[commons] have {len(have)}/48  |  missing {len(miss)}: {miss}")


if __name__ == "__main__":
    main()
