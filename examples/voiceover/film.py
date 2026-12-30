"""Cinetic | Voiceover. A spoken script, its captions and one picture cue.

The captions and the jolt both read their times from voice.json. Speak the
script again and the film follows the new take.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import skia as sk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "skills" / "cinetic-studio" / "scripts"))
import narrate  # noqa: E402
import stage as st  # noqa: E402

FPS = 60
GROUND, INK, ACCENT = 0xFF11151C, 0xFFF4F1EA, 0xFFFF8A3D
CUE = "wrong"


def jolt(age):
    """Size of the surprise, age seconds after the guess fails."""
    return 0. if age < 0 else math.exp(-age * 2.2) * math.sin(age * 38)


def film(words, font, size):
    w, h = size
    unit = min(size) / 1080
    captions = narrate.Captions(words, font, fps=FPS, frame=size, size=80, center=(.5, .44))
    hit = next((s.start for s in words if s.text.casefold().startswith(CUE)), math.inf)
    now, base = .72 * w, .68 * h

    def height(t):
        # The expected rhythm, with the surprise added when the voice names it.
        return 26 * unit * math.sin(t * 3.4) - 190 * unit * jolt(t - hit)

    def scene(t, n):
        surface = sk.Surface(w, h)
        c = surface.getCanvas()
        c.clear(GROUND)
        line = sk.Paint(AntiAlias=True, Style=sk.Paint.kStroke_Style, StrokeWidth=5 * unit,
                        StrokeCap=sk.Paint.kRound_Cap, Color=INK)
        speed = 260 * unit
        past = sk.Path()
        for k, x in enumerate([*range(0, int(now), 2), now]):
            y = base + height(t - (now - x) / speed)
            (past.lineTo if k else past.moveTo)(x, y)
        line.setShader(sk.GradientShader.MakeLinear([(0, 0), (now, 0)], [INK & 0xFFFFFF, INK]))
        c.drawPath(past, line)
        # The guess ahead never sees the jolt coming.
        dot = sk.Paint(AntiAlias=True, Color=(INK & 0xFFFFFF) | 0x70000000)
        step = 26 * unit
        for k in range(1, int((w - now) / step) + 1):
            x = now + k * step
            c.drawCircle(x, base + 26 * unit * math.sin((t + k * step / speed) * 3.4), 3 * unit, dot)
        c.drawCircle(now, base + height(t), 11 * unit, sk.Paint(AntiAlias=True, Color=ACCENT))
        captions.draw(c, n, INK, accent=ACCENT)
        return surface.toarray(colorType=sk.kRGBA_8888_ColorType)[:, :, :3]

    return scene


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("take", type=Path, help="folder written by narrate.py speak")
    p.add_argument("out", type=Path, help="new MP4 path")
    p.add_argument("--font", required=True, help="regular or medium sans, TTF or OTF")
    p.add_argument("--portrait", action="store_true", help="1080 by 1920 for Shorts")
    p.add_argument("--still", type=float, help="save one PNG at this second instead")
    a = p.parse_args()
    words, seconds = narrate.load(a.take / "voice.json")
    size = (1080, 1920) if a.portrait else (1920, 1080)
    scene = film(words, a.font, size)
    if a.still is not None:
        n = round(a.still * FPS)
        rgb = scene(n / FPS, n)
        rgba = np.dstack((rgb, np.full(size[::-1], 255, "u1")))
        sk.Image.fromarray(rgba, colorType=sk.kRGBA_8888_ColorType).save(str(a.out))
        return
    frames = math.floor(seconds * FPS)
    picture = a.out.with_suffix(".silent.mp4")
    st.render(scene, picture, frames / FPS, *size, fps=FPS)
    print(st.finish(picture, a.out, frames / FPS, FPS, bed=(a.take / "voice.wav", 0), fade=.05))
    picture.unlink()


if __name__ == "__main__":
    main()
