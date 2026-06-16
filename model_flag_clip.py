"""Model 6 — flag-CLIP (raw proximity, no subtraction).

Embed each nation's flag with CLIP and score it by RAW cosine similarity to
the CLIP-text embedding of "FIFA World Cup 2026 winners". No loser/contrastive
subtraction — pure closeness, per your instruction.

(Heads-up baked into the design: without the contrastive term, CLIP's flag
color/hubness priors are NOT corrected, so visually 'champion-coded' flags
e.g. green/gold will tend to score high. That is the honest behavior.)
"""
from __future__ import annotations

from pathlib import Path

from config import FLAGS
from harness import Context, Scorer, WINNER_QUERY
from teams import FIFA_TO_ISO2, flag_url


class FlagClipScorer(Scorer):
    name = "M2_flags"
    MODEL = "ViT-B-32"
    PRETRAINED = "laion2b_s34b_b79k"

    def _ensure_flags(self, ctx: Context) -> dict[str, Path]:
        import requests

        paths = {}
        for t in ctx.teams:
            code = ctx.code[t]
            p = FLAGS / f"{code}.png"
            if not p.exists() or p.stat().st_size == 0:
                r = requests.get(flag_url(FIFA_TO_ISO2[code]), timeout=30)
                r.raise_for_status()
                p.write_bytes(r.content)
            paths[t] = p
        return paths

    def score(self, ctx: Context) -> dict[str, float]:
        import open_clip
        import torch
        import torch.nn.functional as F
        from PIL import Image

        paths = self._ensure_flags(ctx)
        device = ctx.device
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.MODEL, pretrained=self.PRETRAINED, device=device)
        model.eval()
        tokenizer = open_clip.get_tokenizer(self.MODEL)

        @torch.no_grad()
        def text_vec(prompts):
            v = model.encode_text(tokenizer(prompts).to(device))
            v = F.normalize(v, dim=-1).mean(0, keepdim=True)
            return F.normalize(v, dim=-1)

        @torch.no_grad()
        def img_vec(path):
            img = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            return F.normalize(model.encode_image(img), dim=-1)

        winner = text_vec(WINNER_QUERY)
        return {t: (img_vec(paths[t]) @ winner.T).item() for t in ctx.teams}
