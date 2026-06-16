"""Model 3 (M3) — anthem vs Dai Dai, via CLAP (audio-vs-audio).

The anchor is the ACTUAL song: each national anthem's CLAP audio embedding is
scored by RAW cosine similarity to the CLAP audio embedding of "Dai Dai"
(Shakira & Burna Boy). No text anchor, no subtraction.

Inputs:
  data/songs/daidai.*    -- a clip you provided (we embed it; the audio can be
                            deleted afterward, only the vector matters)
  data/anthems/<CODE>.*  -- public-domain anthem recordings (Wikimedia Commons)

Hypothesis: teams are ranked by how closely their anthem resembles the official song.
(Reality check: anthems are mostly marches/hymns and Dai Dai is reggaeton-
afrobeats, so the similarities bunch low -- this axis is deliberately noisy.)
"""
from __future__ import annotations

from config import ANTHEMS, SONGS
from harness import Context, Scorer

AUDIO_EXTS = (".ogg", ".oga", ".mp3", ".wav", ".flac", ".m4a")
SR = 48000  # CLAP's expected sampling rate


def _load_audio(path, sr=SR, seconds=30):
    """Load mono audio at `sr`. Falls back to a bundled ffmpeg (imageio-ffmpeg)
    for formats libsndfile can't read directly (e.g. AAC / .m4a)."""
    import librosa

    try:
        wav, _ = librosa.load(str(path), sr=sr, mono=True, duration=seconds)
        if wav is not None and wav.size:
            return wav
    except Exception:
        pass

    import subprocess
    import tempfile

    import imageio_ffmpeg
    import soundfile as sf

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    subprocess.run(
        [exe, "-y", "-i", str(path), "-ar", str(sr), "-ac", "1", "-t", str(seconds), tmp],
        check=True, capture_output=True,
    )
    wav, _ = sf.read(tmp)
    return wav


class AnthemClapScorer(Scorer):
    name = "M3_anthem"
    MODEL = "laion/clap-htsat-unfused"

    def _daidai_path(self):
        for ext in AUDIO_EXTS:
            p = SONGS / f"daidai{ext}"
            if p.exists():
                return p
        for p in sorted(SONGS.glob("*")):  # any audio dropped in songs/
            if p.suffix.lower() in AUDIO_EXTS:
                return p
        return None

    def _anthem_files(self, ctx: Context) -> dict[str, object]:
        found = {}
        for t in ctx.teams:
            code = ctx.code[t]
            for ext in AUDIO_EXTS:
                p = ANTHEMS / f"{code}{ext}"
                if p.exists():
                    found[t] = p
                    break
        return found

    def score(self, ctx: Context) -> dict[str, float]:
        import torch
        import torch.nn.functional as F
        from transformers import ClapModel, ClapProcessor

        song = self._daidai_path()
        if song is None:
            print("  [M3] no Dai Dai clip in data/songs/ -> no scores")
            return {}
        files = self._anthem_files(ctx)
        if not files:
            print("  [M3] no anthem audio in data/anthems/ -> no scores")
            return {}

        device = "cpu"  # CLAP htsat has ops not yet implemented on MPS
        model = ClapModel.from_pretrained(self.MODEL).to(device).eval()
        proc = ClapProcessor.from_pretrained(self.MODEL)
        sr = proc.feature_extractor.sampling_rate

        @torch.no_grad()
        def audio_vec(path):
            wav = _load_audio(path, sr)
            inp = proc(audio=wav, sampling_rate=sr, return_tensors="pt").to(device)
            feats = model.get_audio_features(**inp)
            if not torch.is_tensor(feats):  # transformers 5.x returns an output object
                feats = feats.pooler_output  # (1, 512) projected audio embedding
            return F.normalize(feats, dim=-1)

        anchor = audio_vec(song)  # Dai Dai embedding
        print(f"  [M3] anchor = {song.name}")
        out = {}
        for t, p in files.items():
            try:
                out[t] = float((audio_vec(p) @ anchor.T).item())
            except Exception as e:
                print(f"  [M3] failed on {t} ({p.name}): {type(e).__name__}: {e}")
        print(f"  [M3] scored {len(out)}/{len(ctx.teams)} anthems vs Dai Dai")
        return out
