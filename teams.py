"""Team-level data: the 48 squads, and the FIFA-code -> flag mapping.

The squad CSV (data/SquadLists.csv) has one row per player with these columns:
    Team, Team Code, Number, Position, Player Name, First Name(s),
    Last Name(s), Name on Shirt, DOB, Club, Height (cm), Caps, Goals

Diacritics live in `First Name(s)` / `Last Name(s)` (e.g. "Nicolás", "BELAÏD"),
while `Player Name` is flattened to ASCII. The embedding model uses the
accented columns on purpose.
"""
import pandas as pd

from config import SQUADS_CSV

# FIFA 3-letter codes -> ISO 3166-1 alpha-2 codes used by flagcdn.com.
# UK home nations use flagcdn's special "gb-eng" / "gb-sct" subdivisions.
FIFA_TO_ISO2 = {
    "ALG": "dz", "ARG": "ar", "AUS": "au", "AUT": "at", "BEL": "be",
    "BIH": "ba", "BRA": "br", "CAN": "ca", "CIV": "ci", "COD": "cd",
    "COL": "co", "CPV": "cv", "CRO": "hr", "CUW": "cw", "CZE": "cz",
    "ECU": "ec", "EGY": "eg", "ENG": "gb-eng", "ESP": "es", "FRA": "fr",
    "GER": "de", "GHA": "gh", "HAI": "ht", "IRN": "ir", "IRQ": "iq",
    "JOR": "jo", "JPN": "jp", "KOR": "kr", "KSA": "sa", "MAR": "ma",
    "MEX": "mx", "NED": "nl", "NOR": "no", "NZL": "nz", "PAN": "pa",
    "PAR": "py", "POR": "pt", "QAT": "qa", "RSA": "za", "SCO": "gb-sct",
    "SEN": "sn", "SUI": "ch", "SWE": "se", "TUN": "tn", "TUR": "tr",
    "URU": "uy", "USA": "us", "UZB": "uz",
}


def load_squads() -> pd.DataFrame:
    """Load the 1,248-row squad table (48 teams x 26 players)."""
    return pd.read_csv(SQUADS_CSV)


def team_list(df: pd.DataFrame) -> list[str]:
    """The 48 team names, sorted for stable ordering across models."""
    return sorted(df["Team"].unique().tolist())


def team_code_map(df: pd.DataFrame) -> dict[str, str]:
    """team name -> FIFA 3-letter code."""
    return df.groupby("Team")["Team Code"].first().to_dict()


def flag_url(iso2: str, width: int = 320) -> str:
    return f"https://flagcdn.com/w{width}/{iso2}.png"
