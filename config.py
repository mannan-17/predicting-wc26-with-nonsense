"""Shared paths + device selection for the WC26 ensemble predictor.

Everything is intentionally flat (no package) so you can run `python run.py`
from the project root without import gymnastics.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FLAGS = DATA / "flags"        # model 6 caches flag PNGs here
ANTHEMS = DATA / "anthems"    # M3 anthem audio (Wikimedia Commons)
SONGS = DATA / "songs"        # M3 anchor: the WC song clip (Dai Dai)
OUT = ROOT / "outputs"        # scores.csv + charts land here
SQUADS_CSV = DATA / "SquadLists.csv"

# Create the directories we rely on (no-op if they already exist).
for _d in (DATA, FLAGS, ANTHEMS, SONGS, OUT):
    _d.mkdir(parents=True, exist_ok=True)


def get_device() -> str:
    """Pick the best torch device available on this Mac.

    'mps' = Apple Silicon GPU. We use it for the embedding/CLIP models
    (they're well supported). CLAP defaults to CPU separately because a
    couple of its audio ops aren't implemented on MPS yet.
    """
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
