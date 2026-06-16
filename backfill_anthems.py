"""Backfill the anthems Wikidata's country->anthem->audio chain missed, by
searching Commons for each by its ACTUAL ANTHEM NAME (much more precise than
'<country> national anthem', which returned wrong files). Throttled to avoid
429s; prints each pick so it can be eyeballed for correctness.
"""
from __future__ import annotations

import time

import requests

from config import ANTHEMS

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "WC26-cursed-ensemble/0.2 (personal research; mannan.thakur@klydo.in)"}
AUDIO_EXTS = (".ogg", ".oga", ".mp3", ".wav", ".flac", ".opus")

# FIFA code -> precise anthem-name query
QUERIES = {
    "BIH": "Bosnia Herzegovina state anthem instrumental",
    "COD": "Debout Congolais",
    "CIV": "Abidjanaise",
    "ENG": "God Save the King instrumental",
    "IRQ": "Mawtini Iraq anthem",
    "SCO": "Flower of Scotland",
    "SEN": "Pincez Tous vos Koras",
    "ESP": "Marcha Real instrumental",
}


def search(q: str):
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": q, "gsrnamespace": "6", "gsrlimit": "20",
        "prop": "imageinfo", "iiprop": "url|mime",
    }
    r = requests.get(API, params=params, headers=UA, timeout=30)
    r.raise_for_status()
    pages = (r.json().get("query") or {}).get("pages") or {}
    out = []
    for p in pages.values():
        ii = (p.get("imageinfo") or [{}])[0]
        url = ii.get("url", "") or ""
        mime = ii.get("mime", "") or ""
        title = p.get("title", "") or ""
        if mime.startswith("audio") or url.lower().endswith(AUDIO_EXTS):
            out.append((title, url))
    return out


def main():
    for code, q in QUERIES.items():
        if any((ANTHEMS / f"{code}{e}").exists() for e in AUDIO_EXTS):
            print(f"{code}: already present")
            continue
        try:
            cands = search(q)
        except Exception as e:
            print(f"{code}: search error {e}")
            continue
        if not cands:
            print(f"{code}: NO audio candidates for '{q}'")
            continue
        cands.sort(
            key=lambda c: ("instrument" in c[0].lower()) * 2
            + c[1].lower().endswith((".ogg", ".oga")),
            reverse=True,
        )
        title, url = cands[0]
        ext = next((e for e in AUDIO_EXTS if url.lower().endswith(e)), ".ogg")
        try:
            (ANTHEMS / f"{code}{ext}").write_bytes(
                requests.get(url, headers=UA, timeout=90).content)
            print(f"{code} <- {title}")
        except Exception as e:
            print(f"{code}: download fail {e}")
        time.sleep(2.0)


if __name__ == "__main__":
    main()
