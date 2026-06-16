"""Fix the 3 wrong/missing anthems (CIV, IRQ, BIH) with precise, filtered
Commons searches. We REQUIRE the correct anthem title token and EXCLUDE the
traps that bit us (Lingua Libre pronunciation clips, 'former' anthems, etc.).
Prints candidates + the pick so it can be eyeballed.
"""
from __future__ import annotations

import time

import requests

from config import ANTHEMS

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "WC26-cursed-ensemble/0.2 (personal research; mannan.thakur@klydo.in)"}
AUDIO = (".ogg", ".oga", ".mp3", ".wav", ".flac", ".opus")

JOBS = {
    "BIH": {"q": ["Intermeco Bosnia anthem", "Bosnia and Herzegovina national anthem instrumental",
                  "Državna himna Bosne i Hercegovine"],
            "must": ["intermeco", "himna", "bosn"]},
    "CIV": {"q": ["Abidjanaise", "Ivory Coast national anthem", "hymne national Cote d'Ivoire"],
            "must": ["abidjanaise"]},
    "IRQ": {"q": ["Mawtini Iraqi national anthem", "Mawtini instrumental", "Iraq national anthem"],
            "must": ["mawtini"]},
}
EXCLUDE = ("ll-q", "pamputt", "pronunciation", "former", "1958", "1965", "soviet", "spoken")


def search(q):
    params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": q,
              "gsrnamespace": "6", "gsrlimit": "30", "prop": "imageinfo", "iiprop": "url|mime"}
    r = requests.get(API, params=params, headers=UA, timeout=30)
    r.raise_for_status()
    pages = (r.json().get("query") or {}).get("pages") or {}
    res = []
    for p in pages.values():
        ii = (p.get("imageinfo") or [{}])[0]
        url, mime, title = ii.get("url", "") or "", ii.get("mime", "") or "", p.get("title", "") or ""
        if url and (mime.startswith("audio") or url.lower().endswith(AUDIO)):
            res.append((title, url))
    return res


def main():
    for code in JOBS:  # clear the bad/old files first
        for e in AUDIO:
            p = ANTHEMS / f"{code}{e}"
            if p.exists():
                p.unlink()

    for code, job in JOBS.items():
        pool = []
        for q in job["q"]:
            try:
                pool += search(q)
            except Exception as ex:
                print(f"{code} search err: {ex}")
            time.sleep(1.5)
        uniq, seen = [], set()
        for title, url in pool:
            tl = title.lower()
            if any(x in tl for x in EXCLUDE):
                continue
            if not any(m in tl for m in job["must"]):
                continue
            if url in seen:
                continue
            seen.add(url)
            uniq.append((title, url))
        uniq.sort(key=lambda c: ("instrument" in c[0].lower()) * 2
                  + c[1].lower().endswith((".ogg", ".oga")), reverse=True)
        print(f"== {code}: {len(uniq)} candidate(s)")
        for t, _ in uniq[:5]:
            print("    ", t)
        if uniq:
            title, url = uniq[0]
            ext = next((e for e in AUDIO if url.lower().endswith(e)), ".ogg")
            try:
                (ANTHEMS / f"{code}{ext}").write_bytes(
                    requests.get(url, headers=UA, timeout=90).content)
                print(f"  -> {code} downloaded: {title}")
            except Exception as ex:
                print(f"  {code} download fail: {ex}")
        else:
            print(f"  !! {code}: no matching candidate")


if __name__ == "__main__":
    main()
