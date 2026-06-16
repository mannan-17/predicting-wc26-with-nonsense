"""Build data/managers.json for M4 (manager astrology).

- Current 48 WC26 head coaches: parsed from the live Wikipedia squads page.
- 22 historical WC-winning coaches (1930-2022, Pozzo counts twice; Scaloni
  INCLUDED, no leave-one-out, per spec).
- Birthdates come from Wikidata (P569) via each coach's exact Wikipedia title,
  then mapped to a sun sign.

M4 score for a team = (titles won by managers of that team's coach's sign) /
(total titles = 22). Computed later in model_manager_astro.py.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata

import requests

from config import DATA
from teams import load_squads, team_code_map, team_list

H = {"User-Agent": "WC26-cursed-ensemble/0.3 (research; mannan.thakur@klydo.in)"}
WIKI = "https://en.wikipedia.org/w/api.php"
WD = "https://www.wikidata.org/w/api.php"

# 22 World Cup titles -> winning head coach (exact en.wikipedia titles).
HISTORICAL = [
    ("1930", "Alberto Suppici"), ("1934", "Vittorio Pozzo"), ("1938", "Vittorio Pozzo"),
    ("1950", "Juan López Fontana"), ("1954", "Sepp Herberger"), ("1958", "Vicente Feola"),
    ("1962", "Aymoré Moreira"), ("1966", "Alf Ramsey"), ("1970", "Mário Zagallo"),
    ("1974", "Helmut Schön"), ("1978", "César Luis Menotti"), ("1982", "Enzo Bearzot"),
    ("1986", "Carlos Bilardo"), ("1990", "Franz Beckenbauer"), ("1994", "Carlos Alberto Parreira"),
    ("1998", "Aimé Jacquet"), ("2002", "Luiz Felipe Scolari"), ("2006", "Marcello Lippi"),
    ("2010", "Vicente del Bosque"), ("2014", "Joachim Löw"), ("2018", "Didier Deschamps"),
    ("2022", "Lionel Scaloni"),
]

# norm(wikipedia team name) -> FIFA code, where it differs from the squad label
ALIAS = {
    "czechrepublic": "CZE", "southkorea": "KOR", "turkey": "TUR", "unitedstates": "USA",
    "ivorycoast": "CIV", "capeverde": "CPV", "iran": "IRN", "drcongo": "COD",
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def zodiac(month: int, day: int) -> str:
    md = month * 100 + day
    for cut, sign in [(119, "Capricorn"), (218, "Aquarius"), (320, "Pisces"), (419, "Aries"),
                      (520, "Taurus"), (620, "Gemini"), (722, "Cancer"), (822, "Leo"),
                      (922, "Virgo"), (1022, "Libra"), (1121, "Scorpio"), (1221, "Sagittarius")]:
        if md <= cut:
            return sign
    return "Capricorn"


def current_coaches() -> dict[str, str]:
    """FIFA code -> coach Wikipedia title, from the live squads page."""
    r = requests.get(WIKI, params={"action": "parse", "page": "2026 FIFA World Cup squads",
                                    "prop": "wikitext", "format": "json"}, headers=H, timeout=60)
    wt = r.json()["parse"]["wikitext"]["*"]
    # base map: norm(squad team name) -> FIFA code, plus the wiki-name aliases
    code_by_team = team_code_map(load_squads())
    base = {norm(team): code for team, code in code_by_team.items()}
    base.update(ALIAS)

    team, out = None, {}
    for l in wt.split("\n"):
        h = re.match(r"^=+\s*([^=].*?)\s*=+\s*$", l.strip())
        if h:
            nm = h.group(1).strip()
            if not nm.lower().startswith(("group", "note", "referen", "statist", "see also",
                                          "squad", "draw", "key", "overview")):
                team = nm
        m = re.match(r"^\s*Coach:\s*(.*)$", l)
        if m and team:
            link = re.search(r"\[\[([^\]|]+?)(?:\|[^\]]*)?\]\]", m.group(1))
            code = base.get(norm(team))
            if code and link:
                out[code] = link.group(1)
    return out


def titles_to_dob(titles: list[str]) -> dict[str, str]:
    """Wikipedia title -> ISO-ish DOB string (+YYYY-MM-DD...), via Wikidata."""
    titles = list(dict.fromkeys(titles))
    title2qid = {}
    for i in range(0, len(titles), 40):
        batch = titles[i:i + 40]
        r = requests.get(WIKI, params={"action": "query", "prop": "pageprops",
                                       "ppprop": "wikibase_item", "titles": "|".join(batch),
                                       "redirects": 1, "format": "json"}, headers=H, timeout=60)
        q = r.json().get("query", {})
        norm_map = {n["from"]: n["to"] for n in q.get("normalized", [])}
        redir = {rd["from"]: rd["to"] for rd in q.get("redirects", [])}
        page_qid = {}
        for p in q.get("pages", {}).values():
            qid = p.get("pageprops", {}).get("wikibase_item")
            if qid:
                page_qid[p["title"]] = qid
        for t in batch:
            t2 = norm_map.get(t, t)
            t3 = redir.get(t2, t2)
            title2qid[t] = page_qid.get(t3) or page_qid.get(t2)
        time.sleep(0.3)

    qids = [q for q in set(title2qid.values()) if q]
    qid2dob = {}
    for i in range(0, len(qids), 40):
        batch = qids[i:i + 40]
        r = requests.get(WD, params={"action": "wbgetentities", "ids": "|".join(batch),
                                     "props": "claims", "format": "json"}, headers=H, timeout=60)
        for qid, e in r.json().get("entities", {}).items():
            try:
                qid2dob[qid] = e["claims"]["P569"][0]["mainsnak"]["datavalue"]["value"]["time"]
            except Exception:
                pass
        time.sleep(0.3)

    return {t: qid2dob.get(q) for t, q in title2qid.items() if qid2dob.get(q)}


def sign_of(dob: str) -> str | None:
    m = re.match(r"^[+-](\d{4})-(\d{2})-(\d{2})", dob)
    if not m:
        return None
    mo, da = int(m.group(2)), int(m.group(3))
    if mo == 0 or da == 0:
        return None
    return zodiac(mo, da)


def main():
    cur = current_coaches()
    print(f"[managers] parsed {len(cur)}/48 current coaches")

    all_titles = list(cur.values()) + [name for _, name in HISTORICAL]
    dob = titles_to_dob(all_titles)

    # historical sign counts (per title; Pozzo's two titles both count)
    counts, winners, missing_hist = {}, [], []
    for year, name in HISTORICAL:
        d = dob.get(name)
        s = sign_of(d) if d else None
        winners.append({"year": year, "coach": name, "dob": d, "sign": s})
        if s:
            counts[s] = counts.get(s, 0) + 1
        else:
            missing_hist.append(f"{year} {name}")

    current, missing_cur = {}, []
    for code, title in cur.items():
        d = dob.get(title)
        s = sign_of(d) if d else None
        current[code] = {"coach": title, "dob": d, "sign": s}
        if not s:
            missing_cur.append(f"{code}/{title}")

    out = {"total_titles": len(HISTORICAL), "sign_counts": counts,
           "winners": winners, "current": current}
    (DATA / "managers.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

    print(f"[managers] historical sign counts (total {sum(counts.values())}/22):")
    for s, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"    {s:<12} {n}")
    if missing_hist:
        print("[managers] MISSING historical DOB:", missing_hist)
    print(f"[managers] current coaches with a sign: {48 - len(missing_cur)}/48")
    if missing_cur:
        print("[managers] MISSING current DOB:", missing_cur)


if __name__ == "__main__":
    main()
