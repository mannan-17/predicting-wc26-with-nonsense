"""Synthesize national-anthem MIDIs -> 30s WAV clips for model 7.

Source: Kaggle 'awesomepgm/national-anthems-of-every-country' (CC0), one MIDI
per country, unzipped to data/anthems_src/National Anthems/.

We render with pretty_midi's built-in sine synthesizer (no soundfont needed).
That is lo-fi and out-of-distribution for CLAP — the honest reason model 7 is
provisional — but every team gets the SAME treatment, so cross-team comparison
is at least fair. Swapping in fluidsynth + a General MIDI soundfont here would
materially improve fidelity.

Coverage: 38/48 WC26 teams have a usable anthem here. The 10 with no match
(Austria, Bosnia, Cote d'Ivoire, Congo DR, Croatia, Curacao, Czechia, Germany,
Korea Republic, Uzbekistan) are left out and treated as neutral by the harness.
"""
from __future__ import annotations

import numpy as np
import pretty_midi
import soundfile as sf

from config import ANTHEMS, DATA

SRC = DATA / "anthems_src" / "National Anthems"
SR = 48000      # CLAP's expected sampling rate
SECONDS = 30

# FIFA team code -> MIDI basename in the dataset (dataset typos kept as-is).
MIDI_NAME = {
    "ALG": "algeriea", "ARG": "argentina", "AUS": "australia", "BEL": "belgium",
    "BRA": "brazil", "CAN": "canada", "COL": "colombia", "CPV": "cape_verde",
    "ECU": "ecuador", "EGY": "egypt", "ENG": "united-k", "ESP": "spain",
    "FRA": "france", "GHA": "ghana", "HAI": "haiti", "IRN": "iran",
    "IRQ": "iraq", "JOR": "jordan", "JPN": "japan", "KSA": "saudia",
    "MAR": "morocco", "MEX": "mexico", "NED": "netherl", "NOR": "norway",
    "NZL": "newzeal", "PAN": "panama", "PAR": "paraguay", "POR": "portugal",
    "QAT": "qatar", "RSA": "safrica", "SCO": "scotland", "SEN": "senegal",
    "SUI": "switzer", "SWE": "sweden", "TUN": "tunisia", "TUR": "turkey",
    "URU": "uruguay", "USA": "united-s",
}


def main():
    ok, fail = 0, []
    for code, base in MIDI_NAME.items():
        out = ANTHEMS / f"{code}.wav"
        if out.exists() and out.stat().st_size > 0:
            ok += 1
            continue
        midi = SRC / f"{base}.mid"
        if not midi.exists():
            fail.append(f"{code}(no {base}.mid)")
            continue
        try:
            pm = pretty_midi.PrettyMIDI(str(midi))
            audio = pm.synthesize(fs=SR)[: SR * SECONDS]
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            if peak > 0:
                audio = audio / peak
            sf.write(str(out), audio.astype(np.float32), SR)
            ok += 1
        except Exception as e:
            fail.append(f"{code}({type(e).__name__})")
    print(f"[prep] synthesized {ok}/{len(MIDI_NAME)} anthems -> {ANTHEMS}")
    if fail:
        print("[prep] skipped:", ", ".join(fail))


if __name__ == "__main__":
    main()
