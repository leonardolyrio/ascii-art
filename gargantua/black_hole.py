"""
Gargantua in ASCII: light rays are traced around a black hole.

    python black_hole.py                      preview window
    python black_hole.py --shot 0,1,3,8,11    PNG frames
    python black_hole.py --export reel.mp4    1080x1920 video (needs ffmpeg)
"""

import pygame

from ascii_engine import *

DURATION = 12.0
FORM = True              # False: full art from frame 0 and a perfectly seamless loop

INCLINATION = 74.0       # camera angle measured from the disk axis (90 = edge on)
ROLL = 19.0              # on-screen diagonal tilt, in degrees
CENTER_U, CENTER_V = 0.515, 0.525
VIEW_WIDTH = 22.4        # frame width, in Schwarzschild radii
R_IN, R_OUT = 2.5, 10.9
R_FRONT = 5.6            # inner edge of the near half, so it only crosses the bottom of the shadow

RAMP = glyphs(".:;~+=icvxrnjtfIl1?)(|{}[]7YJCLUXZ0OQmwqpdbkhao523496#MW8&%B@$")

# brightness stops: deep amber, orange, gold, pale yellow, white core
STOPS = np.array([0.00, 0.22, 0.45, 0.70, 0.88, 1.00], dtype=np.float32)
TONES = np.array([[0.40, 0.16, 0.03], [0.74, 0.35, 0.08], [0.94, 0.55, 0.17],
                  [1.00, 0.75, 0.40], [1.00, 0.89, 0.66], [1.00, 0.97, 0.90]], dtype=np.float32)


def trace_rays(x_img, y_img, inclination):
    """Follow each ray backwards from the camera and record where it crosses the disk."""
    inc = np.radians(inclination)
    forward = np.array([0.0, -np.cos(inc), np.sin(inc)])      # disk lies in the y = 0 plane
    right = np.array([1.0, 0.0, 0.0])
    up = np.cross(forward, right)
    pos = (-35.0 * forward + x_img[:, None] * right + y_img[:, None] * up).astype(np.float64)
    vel = np.tile(forward, (len(x_img), 1))
    h2 = np.sum(np.cross(pos, vel) ** 2, axis=1)              # angular momentum squared

    n = len(x_img)
    hit_r = np.zeros((3, n), dtype=np.float32)
    hit_phi = np.zeros((3, n), dtype=np.float32)
    hits = np.zeros(n, dtype=np.int32)
    captured = np.zeros(n, dtype=bool)
    alive = np.arange(n)

    for _ in range(900):
        p, v = pos[alive], vel[alive]
        r = np.linalg.norm(p, axis=1)
        step = np.clip(0.045 * r, 0.03, 1.2)[:, None]
        v = v - 1.5 * (h2[alive] / r ** 5)[:, None] * p * step
        new = p + v * step

        crossed = (p[:, 1] * new[:, 1] < 0)
        if crossed.any():
            k = p[crossed, 1] / (p[crossed, 1] - new[crossed, 1])
            at = p[crossed] + (new[crossed] - p[crossed]) * k[:, None]
            radius = np.hypot(at[:, 0], at[:, 2])
            on_disk = (radius > R_IN) & (radius < R_OUT)
            ids = alive[crossed][on_disk]
            slot = hits[ids]
            room = slot < 3
            hit_r[slot[room], ids[room]] = radius[on_disk][room]
            hit_phi[slot[room], ids[room]] = np.arctan2(at[on_disk, 2], at[on_disk, 0])[room]
            hits[ids[room]] += 1

        pos[alive], vel[alive] = new, v
        r_new = np.linalg.norm(new, axis=1)
        fell = r_new < 1.02
        captured[alive[fell]] = True
        gone = fell | ((r_new > 40.0) & (np.sum(new * v, axis=1) > 0))
        alive = alive[~gone]
        if not len(alive):
            break
    return hit_r, hit_phi, captured


def disk_light(r, phi, t):
    """Emission of the disk: radial profile and orbiting streaks that loop."""
    w = 2.0 * np.pi * (t % DURATION) / DURATION
    r_in = R_IN + (R_FRONT - R_IN) * smoothstep(-np.sin(phi) * 1.6)
    edge_in = smoothstep((r - r_in) / 0.6)
    edge_out = 1.0 - smoothstep((r - 7.0) / (R_OUT - 7.0))
    profile = edge_in * edge_out ** 0.8 * (0.36 + 0.95 * np.exp(-(r - r_in) / 3.4))

    # three speeds, blended by radius (inner matter orbits faster)
    streak = np.zeros_like(r)
    weight = np.zeros_like(r)
    for turns, center in ((3, 3.4), (2, 5.8), (1, 8.8)):
        k = np.exp(-((r - center) / 1.9) ** 2) + 1e-4
        a = phi + turns * w
        streak += k * fbm(r * 2.3 + 2.2 * np.cos(a) + turns * 9.0, 2.2 * np.sin(a) + r * 0.9)
        weight += k
    streak /= weight
    bands = 0.78 + 0.42 * noise(r * 3.1, np.float32(4.0))
    return profile * bands * (0.30 + 1.45 * smoothstep((streak - 0.22) / 0.56))


def fill_gaps(v, strength=0.78):
    """Raise small dark holes towards the average of their neighbours."""
    total = sum(np.roll(np.roll(v, dy, 0), dx, 1) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2))
    return np.maximum(v, total / 25.0 * strength)


class Gargantua:
    def __init__(self):
        self.cache = {}

    def geometry(self, g):
        key = (g.cols, g.rows)
        if key not in self.cache:
            ss = 2                                            # 2x2 rays per cell
            cw, ch = g.cw / ss, g.ch / ss
            px = (np.arange(g.cols * ss) + 0.5) * cw - CENTER_U * g.cols * g.cw
            py = CENTER_V * g.rows * g.ch - (np.arange(g.rows * ss) + 0.5) * ch
            unit = VIEW_WIDTH / (g.cols * g.cw)
            X, Y = np.meshgrid(px * unit, py * unit)
            a = np.radians(ROLL)
            x = X * np.cos(a) - Y * np.sin(a)                 # roll: left tip goes up
            y = X * np.sin(a) + Y * np.cos(a)
            hit_r, hit_phi, captured = trace_rays(x.ravel(), y.ravel(), INCLINATION)

            # taper: the allowed half height shrinks towards both tips
            body = np.clip(1.0 - (x / 10.6) ** 2, 0.0, 1.0)
            height = np.where(y > 0, 0.4 + 3.9 * body ** 1.1, 0.6 + 6.0 * body ** 1.5)
            taper = smoothstep((height - np.abs(y)) / 1.4 + 0.35).ravel()

            # photon ring, measured at cell centres so it stays a continuous line
            def per_cell(a):
                return a.reshape(g.rows, ss, g.cols, ss).mean(axis=(1, 3))

            b = np.hypot(per_cell(x), per_cell(y))
            near = (hit_r[0] > R_FRONT) & (np.sin(hit_phi[0]) < -0.25)   # front half hides the ring
            front = per_cell(near.reshape(x.shape).astype(np.float32))
            ring = np.exp(-((b - 2.78) / 0.20) ** 4)
            inner = b < 2.60
            gap = np.exp(-((b - 3.20) / 0.15) ** 2)                      # dark lane sets the ring apart
            lit = (1.0 + 0.50 * np.clip(-X / 7.0, -0.8, 1.0)).ravel()          # left side brighter
            lit *= (1.0 + 1.60 * np.exp(-(((X + 3.0) / 2.4) ** 2 + ((Y - 1.8) / 1.7) ** 2))).ravel()

            rng = np.random.default_rng(5)
            self.cache[key] = dict(
                hit_r=hit_r, hit_phi=hit_phi, ring=ring.astype(np.float32), gap=gap.astype(np.float32), taper=taper, lit=lit,
                front=front, inner=inner, captured=captured,
                X=X.ravel(), Y=Y.ravel(), ss=ss,
                grain=rng.uniform(0.0, 1.0, (g.rows, g.cols)).astype(np.float32),
                pick=rng.integers(-5, 6, (g.rows, g.cols)),
                stars=rng.random((g.rows, g.cols)).astype(np.float32),
            )
        return self.cache[key]

    def frame(self, t, g):
        geo = self.geometry(g)
        char, fg, bg = g.canvas()
        w = 2.0 * np.pi * (t % DURATION) / DURATION

        # the disk opens outwards from the thin ring of light
        opening = progress(t, 0.15, 2.6) if FORM else 1.0
        limit = R_IN + 1.2 + (R_OUT - R_IN) * opening

        n = geo["lit"].size
        light = np.zeros(n, dtype=np.float32)
        veil = np.ones(n, dtype=np.float32)                   # how much still shows through
        for r, phi, share in zip(geo["hit_r"], geo["hit_phi"], (1.0, 0.75, 0.55)):
            on = (r > 0) & (r < limit)
            if not on.any():
                continue
            e = np.zeros(n, dtype=np.float32)
            e[on] = disk_light(r[on], phi[on], t) * smoothstep((limit - r[on]) / 1.2)
            light += veil * e * share
            veil *= 1.0 - np.clip(e * 1.6, 0.0, 0.92)

        light *= geo["lit"] * geo["taper"] * (0.35 + 0.65 * smoothstep(opening * 2.2))

        # average the supersamples of each cell
        ss = geo["ss"]
        cell = light.reshape(g.rows, ss, g.cols, ss).mean(axis=(1, 3))
        # at t = 0 the ring is a full circle; the front of the disk then slides over it
        open_sky = 1.0 - geo["front"] * smoothstep((limit - R_FRONT) / 2.0)
        hole = geo["inner"] & (open_sky > 0.5)                # pure black disc
        value = fill_gaps(1.0 - np.exp(-2.20 * cell))         # soft highlight roll-off
        value *= 1.0 - 0.52 * geo["gap"] * open_sky
        ring = geo["ring"] * open_sky
        value = np.maximum(value, ring * 0.93)
        value[hole] = 0.0

        # grain: neighbouring characters never share the same brightness
        shimmer = noise(geo["grain"] * 40.0 + 2.0 * np.cos(w * 3), geo["pick"] + 2.0 * np.sin(w * 3))
        tone = np.clip(value * (0.62 + 0.55 * geo["grain"] + 0.24 * shimmer), 0.0, 1.0)

        visible = value > 0.035
        index = (value ** 0.75 * (len(RAMP) - 1)).astype(np.int32) + geo["pick"]
        char[visible] = RAMP[np.clip(index, 0, len(RAMP) - 1)][visible]
        color = np.stack([np.interp(tone, STOPS, TONES[:, i]) for i in range(3)], axis=-1)
        presence = np.clip(0.55 + 1.05 * tone, 0.0, 1.0)[..., None]
        fg[:] = color * presence * visible[..., None]
        bg[:] = color * (0.20 * value ** 1.25)[..., None]
        halo = ring > 0.45
        fg[halo] = rgb(1.0, 0.93, 0.74) * (0.80 + 0.20 * geo["grain"][halo, None])
        char[halo] = glyphs("@#8&$MWB")[geo["pick"][halo] % 8]
        bg[halo] = rgb(0.24, 0.17, 0.07)

        # a few dim stars, never inside the shadow
        shadow = geo["captured"].reshape(g.rows, ss, g.cols, ss).mean(axis=(1, 3)) > 0.5
        star = (geo["stars"] > 0.994) & ~visible & ~shadow & ~hole
        blink = 0.55 + 0.45 * np.sin(w * 4 + geo["grain"] * 50.0)
        char[star] = np.where(geo["grain"] > 0.8, code("+"), code("."))[star]
        fg[star] = (rgb(0.50, 0.55, 0.70) * blink[..., None])[star]
        return char, fg, bg


_fonts = {}


def hud(target, t, char, art_h):
    """Title at the start, live letter counter at the bottom of the art."""
    width = target.get_width()
    if width not in _fonts:
        _fonts[width] = [pygame.font.SysFont("dejavusansmono,consolas,monospace", max(10, width // d))
                         for d in (21, 36)]
    big, small = _fonts[width]

    alpha = int(255 * (1.0 - progress(t, 2.8, 3.6)))
    if alpha > 0:
        title = big.render("python drew gargantua", True, (240, 232, 214))
        title.set_alpha(alpha)
        target.blit(title, ((width - title.get_width()) // 2, int(art_h * 0.13)))

    y = art_h - int(width * 0.075)
    left = small.render(f"letters {int((char != 0).sum()):>5}", True, (150, 158, 180))
    right = small.render("running · 30 fps", True, (150, 158, 180))
    target.blit(left, (width // 20, y))
    target.blit(right, (width - width // 20 - right.get_width(), y))


if __name__ == "__main__":
    run(Gargantua(), duration=DURATION, title="Gargantua in ASCII", art_ratio=0.70,
        overlay=hud, code_speed=2.0, code_start="def trace_rays", font=13,
        renderer=dict(bold=True, bloom=((4, 105), (16, 95)), bloom_cut=62))
