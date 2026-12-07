#!/usr/bin/env python3
"""
SATURN — a raytraced ASCII planet for your terminal.
Python + NumPy. Run:  python saturn.py     (Ctrl+C to quit)

Needs a truecolor terminal (Windows Terminal, iTerm2, VS Code, most Linux ones).
Tip: make the window big and the font small for extra detail.
"""
import math
import os
import shutil
import sys
import time

import numpy as np

# ================= TWEAK ME =================
FPS = 30
DIST = 5.8            # camera distance (smaller = bigger planet)
FOV = 0.5
R_IN, R_OUT = 1.25, 2.3   # ring radii (planet radius = 1)
LIGHT = (-0.8, 0.45, -0.55)
CAPTION = "S A T U R N   ·   ctrl+c to exit"
# ============================================

RAMP = np.array(list(" .,:;i1tfLCG08@"))
NEB = np.array(list(" .:"))
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])


class View:
    """Everything that depends on terminal size, built once per resize."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        jj, ii = np.mgrid[0:H, 0:W]
        # terminal cells are ~2x taller than wide -> squash x by 0.5
        self.x = (ii + 0.5 - W / 2) / (H / 2) * 0.5
        self.y = (H / 2 - (jj + 0.5)) / (H / 2)
        d = np.stack([self.x * FOV, self.y * FOV, np.ones((H, W))], -1)
        self.d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        self.bayer = (np.tile(BAYER, (H // 4 + 1, W // 4 + 1))[:H, :W] + 0.5) / 16 - 0.5

        rng = np.random.default_rng(7)
        n = max(55, W * H // 34)
        self.sx = rng.uniform(0, W, n)
        self.sy = rng.integers(0, H, n)
        self.sb = rng.uniform(0.25, 1.0, n)
        self.spd = 0.6 + 2.4 * self.sb            # brighter = closer = faster (parallax)
        self.sp = rng.uniform(0, 6.28, n)
        self.sf = rng.uniform(0.8, 3.0, n)
        tints = np.array([[255, 255, 255], [190, 210, 255], [255, 230, 190]], float)
        self.scol = tints[rng.integers(0, 3, n)]


def hit_sphere(o, d, c, r):
    oc = o - c
    b = d @ oc
    disc = b * b - (oc @ oc - r * r)
    ok = disc > 0
    t = -b - np.sqrt(np.where(ok, disc, 0.0))
    return np.where(ok & (t > 0), t, np.inf)


def ring_density(r):
    base = np.where(r < 1.5, 0.32, np.where(r < 1.92, 1.0, np.where(r < 2.0, 0.0, 0.68)))
    band = 0.76 + 0.16 * np.sin(r * 70) * np.sin(r * 23 + 1) + 0.08 * np.sin(r * 155)
    grooves = np.ones_like(r)
    for radius, width in ((1.38, 0.012), (1.68, 0.018), (2.10, 0.014), (2.21, 0.02)):
        grooves *= 1 - 0.78 * np.exp(-((r - radius) / width) ** 2)
    return np.clip(base * band * grooves, 0, 1)


def render(v, t):
    H, W = v.H, v.W

    # ---- orientation: tilt + roll, gently breathing
    tilt = -(0.55 + 0.12 * math.sin(t * 0.21))
    roll = -0.42 + 0.10 * math.sin(t * 0.13)
    c, s = math.cos(tilt), math.sin(tilt)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    c, s = math.cos(roll), math.sin(roll)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    R = Rz @ Rx                                   # planet frame -> world
    o = np.array([0.0, 0.0, -DIST]) @ R           # camera in planet frame
    d = v.d @ R
    L = np.array(LIGHT, float)
    L /= np.linalg.norm(L)
    L = L @ R
    if abs(L[1]) < 1e-6:
        L[1] = 1e-6

    # ---- intersections
    tp = hit_sphere(o, d, np.zeros(3), 1.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        tr = -o[1] / d[..., 1]
    tr = np.where(tr > 0, tr, np.inf)
    pr = o + d * np.where(np.isfinite(tr), tr, 0)[..., None]
    rr = np.hypot(pr[..., 0], pr[..., 2])
    dens = ring_density(rr)
    tr = np.where((rr > R_IN) & (rr < R_OUT) & (dens > 0.12), tr, np.inf)

    moon_orbits = np.array([3.15, 2.82, 3.85])
    moon_sizes = np.array([0.15, 0.095, 0.075])
    moon_phase = np.array([0.0, 0.55, -0.55])
    moon_speed = np.array([0.45, 0.68, 0.23])
    moon_angles = t * moon_speed + moon_phase
    moon_centers = np.stack((
        moon_orbits * np.cos(moon_angles),
        np.array([0.06, 0.24, -0.18]),
        moon_orbits * np.sin(moon_angles),
    ), axis=-1)
    moon_hits = np.stack([hit_sphere(o, d, center, size)
                          for center, size in zip(moon_centers, moon_sizes)], axis=-1)
    moon_idx = np.argmin(moon_hits, axis=-1)
    tm = np.min(moon_hits, axis=-1)

    tmin = np.minimum(np.minimum(tp, tr), tm)
    hitP = np.isfinite(tp) & (tp == tmin)
    hitR = np.isfinite(tr) & (tr == tmin) & ~hitP
    hitM = np.isfinite(tm) & (tm == tmin) & ~hitP & ~hitR
    obj = hitP | hitR | hitM

    I = np.zeros((H, W))
    col = np.zeros((H, W, 3))

    # ---- planet
    p = o + d * np.where(hitP, tp, 0)[..., None]
    lam = np.clip(p @ L, 0, 1)
    tl = -p[..., 1] / L[1]                         # ring shadow on the planet
    q = p + L * tl[..., None]
    rq = np.hypot(q[..., 0], q[..., 2])
    sh = np.where((tl > 0) & (rq > R_IN) & (rq < R_OUT), ring_density(rq), 0)
    lam = lam * (1 - 0.75 * np.clip(sh, 0, 1))
    rim = (1 - np.clip(-(d * p).sum(-1), 0, 1)) ** 3
    Ip = np.clip(0.05 + 0.95 * lam ** 0.9 + 0.10 * rim * lam, 0, 1)
    lat = p[..., 1]
    lon = np.arctan2(p[..., 2], p[..., 0]) + t * 0.22
    warp = 0.13 * np.sin(lon * 3.5 + lat * 8) + 0.07 * np.sin(lon * 8 - lat * 13)
    bands = lat * 15 + warp + 0.45 * np.sin(lon * 3 + lat * 6) + 0.2 * np.sin(lon * 7 - lat * 3)
    bnd = 0.5 + 0.5 * np.sin(bands)
    polar = np.clip((lat - 0.72) / 0.18, 0, 1)
    hexagon = 0.5 + 0.5 * np.sin(lon * 6 + 0.25 * np.sin(lon * 12 + lat * 8))
    bnd = np.clip(bnd + polar * 0.14 * (hexagon - 0.5), 0, 1)
    c1, c2 = np.array([232, 200, 150.0]), np.array([168, 118, 72.0])
    base = (c1 + (c2 - c1) * bnd[..., None]) * (1 - 0.25 * lat ** 2)[..., None]
    storm_lon = (lon - (0.7 + t * 0.025) + math.pi) % (2 * math.pi) - math.pi
    storm = np.exp(-((lat - 0.12) / 0.105) ** 2 - (storm_lon / 0.24) ** 2)
    base = base * (1 - 0.68 * storm[..., None]) + np.array([238, 210, 166.0]) * (0.68 * storm[..., None])
    I = np.where(hitP, Ip * (0.7 + 0.3 * bnd), I)
    col = np.where(hitP[..., None], base * np.clip(Ip * 1.15 + 0.05, 0, 1)[..., None], col)

    # ---- rings
    b = pr @ L
    in_shadow = ((b * b - ((pr * pr).sum(-1) - 1)) > 0) & (b < 0)
    Ir = np.clip(dens * np.where(in_shadow, 0.08, 1.0) + 0.05 * dens, 0, 1)
    mix = (0.5 + 0.5 * np.sin(rr * 23))[..., None]
    rbase = np.array([226, 205, 165.0]) * mix + np.array([190, 175, 150.0]) * (1 - mix)
    I = np.where(hitR, Ir, I)
    col = np.where(hitR[..., None], rbase * (0.2 + 0.8 * Ir)[..., None], col)

    # ---- moon
    pm = o + d * np.where(hitM, tm, 0)[..., None]
    mc = moon_centers[moon_idx]
    mr = moon_sizes[moon_idx]
    Im = np.clip(((pm - mc) / mr[..., None]) @ L, 0, 1) * 0.95 + 0.05
    I = np.where(hitM, Im, I)
    moon_colors = np.array([[205, 205, 215.0], [174, 190, 210.0], [226, 198, 164.0]])
    col = np.where(hitM[..., None], moon_colors[moon_idx] * Im[..., None], col)

    # ---- background: nebula
    warped_y = v.y * 2.2 + 0.35 * np.sin(v.x * 2.4 + t * 0.04)
    neb = (0.5 + 0.20 * np.sin(v.x * 2.3 + warped_y * 1.7 + t * 0.10)
           + 0.17 * np.sin(v.x * 1.1 - warped_y * 3.1 - t * 0.07)
           + 0.08 * np.sin(v.x * 5.2 + warped_y * 4.6))
    nv = np.clip((neb - 0.43) * 2.0, 0, 1) * 0.9
    nidx = np.clip(np.floor(nv * 2 + 0.5 + v.bayer * 0.9), 0, 2).astype(int)
    ch = NEB[nidx]
    hue = 0.5 + 0.5 * np.sin(v.x * 1.4 - v.y * 1.8)
    rgb = np.stack((45 + 100 * nv * hue, 30 + 55 * nv, 75 + 165 * nv * (1 - 0.45 * hue)), axis=-1)

    # ---- background: stars (drift left, twinkle)
    xi = ((v.sx - t * v.spd) % W).astype(int)
    tb = v.sb * (0.65 + 0.35 * np.sin(t * v.sf + v.sp))
    ch[v.sy, xi] = np.where(tb > 0.78, "*", np.where(tb > 0.5, "+", "."))
    rgb[v.sy, xi] = v.scol * (0.35 + 0.65 * tb)[:, None]

    # ---- composite objects (ordered dithering = smooth shading)
    idx = np.clip(np.floor(I * (len(RAMP) - 1) + 0.5 + v.bayer * 0.9), 0, len(RAMP) - 1).astype(int)
    idx = np.maximum(idx, 1)                       # keep the dark side faintly visible
    ch = np.where(obj, RAMP[idx], ch)
    rgb = np.where(obj[..., None], col, rgb)

    # ---- caption
    for k, cc in enumerate(CAPTION[: max(0, W - 4)]):
        ch[H - 1, k + 2] = cc
        rgb[H - 1, k + 2] = (120, 120, 150)

    return ch, np.clip(rgb, 0, 255).astype(np.uint8)


def to_ansi(ch, rgb):
    q = rgb & 0xF8                                  # quantise -> fewer color escapes
    key = (q[..., 0].astype(np.int32) << 16) | (q[..., 1].astype(np.int32) << 8) | q[..., 2]
    cache = {}
    rows = []
    for crow, krow in zip(ch.tolist(), key.tolist()):
        parts, prev = [], -1
        for c, k in zip(crow, krow):
            if c == " ":
                parts.append(" ")
                continue
            if k != prev:
                e = cache.get(k)
                if e is None:
                    e = cache[k] = f"\x1b[38;2;{k >> 16};{(k >> 8) & 255};{k & 255}m"
                parts.append(e)
                prev = k
            parts.append(c)
        rows.append("".join(parts) + "\x1b[0m")
    return "\x1b[H" + "\n".join(rows)


def main():
    if os.name == "nt":
        os.system("")                               # enable ANSI on Windows
    out = sys.stdout
    out.write("\x1b[?1049h\x1b[?25l\x1b[2J")
    view, size = None, None
    t0 = time.perf_counter()
    try:
        while True:
            start = time.perf_counter()
            cols, rows = shutil.get_terminal_size((100, 32))
            if (cols, rows) != size:
                size = (cols, rows)
                view = View(cols, rows - 1)
                out.write("\x1b[2J")
            ch, rgb = render(view, start - t0)
            out.write(to_ansi(ch, rgb))
            out.flush()
            wait = 1 / FPS - (time.perf_counter() - start)
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        out.flush()


if __name__ == "__main__":
    main()