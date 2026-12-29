#!/usr/bin/env python3
"""Draw the animated illustration of the home page: a Kalman filter that follows a hidden trend (Week 4).

Writes site_assets/filter.gif and the still image site_assets/filter.png, which visitors see if their
device asks for reduced motion. The website build copies both files and does not run this script.
The data are simulated. Requires cairocffi (pip install cairocffi) and ffmpeg.
"""
import math
import random
import subprocess
from pathlib import Path

import cairocffi as cairo

ASSETS = Path(__file__).resolve().parent / "site_assets"
WIDTH, HEIGHT, SCALE, FPS = 540, 400, 2, 20
SEED, N = 11, 70
SIGMA_NOISE, SIGMA_TREND = 0.55, 0.17
PAPER, TEAL, GOLD, BAND, CORAL = "#F4F8F8", "#0F4C5C", "#D9A02B", "#F3E3BC", "#C8553D"
START, RUN, HOLD, FADE = 0.4, 7.0, 2.4, 0.8      # seconds


def rgb(colour):
    return tuple(int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(rgb(a), rgb(b)))


def simulate(rng):
    """Local level model with a vague start: hidden trend, observations, filtered level and its standard error."""
    trend, data, level, error = [], [], [], []
    mu, a, p = 0.0, 0.0, 4.0
    for _ in range(N):
        mu += rng.gauss(0, SIGMA_TREND)
        y = mu + rng.gauss(0, SIGMA_NOISE)
        p += SIGMA_TREND ** 2
        gain = p / (p + SIGMA_NOISE ** 2)
        a, p = a + gain * (y - a), (1 - gain) * p
        for series, value in ((trend, mu), (data, y), (level, a), (error, math.sqrt(p))):
            series.append(value)
    return trend, data, level, error


def draw(series, progress, fade):
    trend, data, level, error = series
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, WIDTH * SCALE, HEIGHT * SCALE)
    ctx = cairo.Context(surface)
    ctx.scale(SCALE, SCALE)
    ctx.set_source_rgb(*rgb(PAPER))
    ctx.paint()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    low, high = min(data) - 0.3, max(data) + 0.3
    px = lambda i: 24 + i * (WIDTH - 48) / (N - 1)
    py = lambda v: HEIGHT - 24 - (v - low) / (high - low) * (HEIGHT - 48)
    clip = lambda v: min(max(v, low - 1), high + 1)
    last = progress * (N - 1)
    whole = int(last)
    if last <= 0:
        return surface

    def points(values):
        out = [(px(i), py(clip(values[i]))) for i in range(whole + 1)]
        if whole < N - 1:
            t = last - whole
            out.append((px(last), py(clip(values[whole] * (1 - t) + values[whole + 1] * t))))
        return out

    def path(values):
        for k, q in enumerate(values):
            ctx.line_to(*q) if k else ctx.move_to(*q)

    path(points([a + 1.96 * e for a, e in zip(level, error)]) + points([a - 1.96 * e for a, e in zip(level, error)])[::-1])
    ctx.close_path()
    ctx.set_source_rgb(*mix(BAND, PAPER, fade))
    ctx.fill()
    ctx.set_dash([5, 6])
    ctx.set_line_width(2)
    ctx.set_source_rgb(*mix(CORAL, PAPER, fade))
    path(points(trend))
    ctx.stroke()
    ctx.set_dash([])
    for i in range(whole + 1):
        grow = min((last - i) / 1.2, 1)
        ctx.arc(px(i), py(data[i]), 1e-3 + 3.6 * grow + 2.2 * math.sin(math.pi * grow), 0, 2 * math.pi)
        ctx.set_source_rgb(*mix(GOLD, PAPER, fade))
        ctx.fill()
    line = points(level)
    path(line)
    ctx.set_line_width(4)
    ctx.set_source_rgb(*mix(TEAL, PAPER, fade))
    ctx.stroke()
    ctx.arc(*line[-1], 6, 0, 2 * math.pi)
    ctx.fill()
    return surface


def main():
    series = simulate(random.Random(SEED))
    total = START + RUN + HOLD + FADE
    draw(series, 1, 0).write_to_png(str(ASSETS / "filter.png"))
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", f"{WIDTH * SCALE}x{HEIGHT * SCALE}", "-r", str(FPS), "-i", "-",
               "-vf", "split[a][b];[a]palettegen=max_colors=64:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", str(ASSETS / "filter.gif")]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    for k in range(round(total * FPS)):
        time = k / FPS
        frame = draw(series, min(max((time - START) / RUN, 0), 1), min(max((time - START - RUN - HOLD) / FADE, 0), 1))
        pipe.stdin.write(bytes(frame.get_data()))
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
