"""
3D Christmas Snow Globe in ASCII — Reels / Vertical 9:16 Edition
Interactive real-time 3D ASCII renderer using NumPy and pygame-ce,
with a scrolling source-code panel at the bottom for Reels/TikTok/Shorts.

Controls:
    Space : Pause / Resume
    R     : Restart animation
    G     : Shake / swirl snow gust
    S     : Save PNG screenshot
    Esc   : Quit

Export high-quality 1080x1920 MP4 for Reels (requires ffmpeg in PATH):
    python snow_globe.py --export merry_christmas_reels.mp4
"""

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pygame

# ==============================================================================
# Configuration & Customization
# ==============================================================================
MESSAGE = "M E R R Y   C H R I S T M A S   <3"
LOOP_DURATION = 18.0
FPS = 30

# Timeline (seconds)
T_BASE = (-1.2, 0.3)                    # Wooden & gold base builds up
T_SCENE = (-0.6, 1.1)                   # Cabin & pine tree grow inside
T_DOME = (-0.3, 1.4)                    # Glass dome sweeps closed
T_DECOR = (1.1, 1.8)                    # Ornaments & star pop on with flash
T_SNOW = (0.9, 2.0)                     # Snow & chimney smoke start
T_MSG = 3.0                             # Message starts typing out
GUST_TIMES = (6.2, 12.2)                # Automatic snow-swirl gusts

# ASCII character ramps (dark -> bright)
RAMPS = [
    " .:-;!",
    "iltrfjcvxz=+",
    "aeoun0{}[]<>",
    "08B$#&%Q@",
]
CHAR_OFFSET = 32
FILL_TABLE = np.array(
    [[ord(r[i % len(r)]) - CHAR_OFFSET for i in range(12)] for r in RAMPS],
    dtype=np.int32,
)

# Material IDs
(
    MAT_BASE_WOOD,
    MAT_BASE_GOLD,
    MAT_SNOW_GROUND,
    MAT_TRUNK,
    MAT_PINE,
    MAT_CABIN_WALL,
    MAT_CABIN_ROOF,
    MAT_WINDOW,
    MAT_ORNAMENT_RED,
    MAT_ORNAMENT_GOLD,
    MAT_STAR,
    MAT_GLASS,
    MAT_SNOWFLAKE,
    MAT_SMOKE,
    MAT_BG_STAR,
) = range(15)

PALETTE = np.array(
    [
        [150, 82, 46],    # MAT_BASE_WOOD
        [255, 200, 86],   # MAT_BASE_GOLD
        [225, 238, 255],  # MAT_SNOW_GROUND
        [120, 74, 42],    # MAT_TRUNK
        [44, 178, 86],    # MAT_PINE
        [196, 128, 78],   # MAT_CABIN_WALL
        [235, 242, 255],  # MAT_CABIN_ROOF
        [255, 215, 110],  # MAT_WINDOW
        [255, 52, 72],    # MAT_ORNAMENT_RED
        [255, 210, 90],   # MAT_ORNAMENT_GOLD
        [255, 238, 130],  # MAT_STAR
        [150, 215, 255],  # MAT_GLASS
        [240, 248, 255],  # MAT_SNOWFLAKE
        [180, 195, 215],  # MAT_SMOKE
        [185, 215, 255],  # MAT_BG_STAR
    ],
    dtype=np.float32,
) / 255.0

WHITE = np.array([1.0, 1.0, 1.0], dtype=np.float32)

# Camera framing for the top globe section
FOCAL = 2.35
CENTER_Y = 0.49
GLOBE_RADIUS = 0.88
GLOBE_CENTER_Y = 0.14


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def progress(t, start, end):
    return smoothstep((t - start) / max(end - start, 1e-5))


# ==============================================================================
# 3D Procedural Geometry Builders
# ==============================================================================
def build_base():
    """Creates the tiered wooden & gold pedestal under the globe."""
    pts, norms, mats, parts = [], [], [], []
    rings = [
        (-0.88, -0.76, 0.82, 0.76, MAT_BASE_WOOD, 10, 90, 8),
        (-0.76, -0.71, 0.77, 0.74, MAT_BASE_GOLD, 11, 90, 4),
        (-0.71, -0.58, 0.73, 0.64, MAT_BASE_WOOD, 12, 85, 9),
        (-0.58, -0.53, 0.66, 0.66, MAT_BASE_GOLD, 13, 85, 4),
    ]
    for yb, yt, rb, rt, mat, pid, nt, ny in rings:
        theta = np.linspace(0, 2 * np.pi, nt, endpoint=False)
        v = np.linspace(0, 1, ny)
        T, V = np.meshgrid(theta, v)
        r = rb + (rt - rb) * V
        y = yb + (yt - yb) * V
        x = r * np.cos(T)
        z = r * np.sin(T)
        p = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        n = np.stack([np.cos(T), np.full_like(T, 0.18), np.sin(T)], axis=-1).reshape(-1, 3)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
        pts.append(p)
        norms.append(n)
        mats.append(np.full(len(p), mat, dtype=np.int32))
        parts.append(np.full(len(p), pid, dtype=np.int32))

    u = np.linspace(-0.26, 0.26, 22)
    v = np.linspace(-0.69, -0.60, 5)
    U, V = np.meshgrid(u, v)
    z_plate = -np.sqrt(np.maximum(0.69**2 - U**2, 0.01)) - 0.015
    p_plate = np.stack([U, V, z_plate], axis=-1).reshape(-1, 3)
    n_plate = np.tile([0.0, 0.0, -1.0], (len(p_plate), 1))
    pts.append(p_plate)
    norms.append(n_plate)
    mats.append(np.full(len(p_plate), MAT_BASE_GOLD, dtype=np.int32))
    parts.append(np.full(len(p_plate), 14, dtype=np.int32))

    return (
        np.vstack(pts).astype(np.float32),
        np.vstack(norms).astype(np.float32),
        np.concatenate(mats),
        np.concatenate(parts),
    )


def build_snow_ground():
    """Creates the snowy floor inside the lower hemisphere of the globe."""
    r_vals = np.linspace(0.02, GLOBE_RADIUS * 0.87, 18)
    t_vals = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    R, T = np.meshgrid(r_vals, t_vals)
    x = R * np.cos(T)
    z = R * np.sin(T)
    y = -0.50 + 0.045 * np.cos(R * 3.2) + 0.018 * np.sin(3 * T) * (R / GLOBE_RADIUS)
    p = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    n = np.tile([0.0, 1.0, 0.0], (len(p), 1))
    return (
        p.astype(np.float32),
        n.astype(np.float32),
        np.full(len(p), MAT_SNOW_GROUND, dtype=np.int32),
        np.full(len(p), 20, dtype=np.int32),
    )


def build_pine_tree(offset_x=-0.24, offset_z=0.05):
    """Creates a 3D layered pine tree with trunk, ornaments, and top star."""
    pts, norms, mats, parts = [], [], [], []

    th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    vy = np.linspace(-0.50, -0.32, 8)
    T, V = np.meshgrid(th, vy)
    p_tr = np.stack([0.055 * np.cos(T) + offset_x, V, 0.055 * np.sin(T) + offset_z], axis=-1).reshape(-1, 3)
    n_tr = np.stack([np.cos(T), np.zeros_like(T), np.sin(T)], axis=-1).reshape(-1, 3)
    pts.append(p_tr); norms.append(n_tr)
    mats.append(np.full(len(p_tr), MAT_TRUNK, dtype=np.int32))
    parts.append(np.full(len(p_tr), 30, dtype=np.int32))

    tiers = [
        (-0.36, -0.08, 0.34, 0.06, 31),
        (-0.16, 0.14, 0.27, 0.05, 32),
        (0.06, 0.34, 0.20, 0.04, 33),
        (0.26, 0.52, 0.13, 0.00, 34),
    ]
    for yb, yt, rb, rt, pid in tiers:
        th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        vv = np.linspace(0, 1, 12)
        T, V = np.meshgrid(th, vv)
        scallop = 1.0 + 0.09 * np.sin(7 * T) * (1.0 - V)
        r = (rb + (rt - rb) * V) * scallop
        y = yb + (yt - yb) * V
        x = r * np.cos(T) + offset_x
        z = r * np.sin(T) + offset_z
        p = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        n = np.stack([np.cos(T), np.full_like(T, 0.45), np.sin(T)], axis=-1).reshape(-1, 3)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
        pts.append(p); norms.append(n)
        mats.append(np.full(len(p), MAT_PINE, dtype=np.int32))
        parts.append(np.full(len(p), pid, dtype=np.int32))

    rng = np.random.default_rng(42)
    orn_pts, orn_mats = [], []
    for k in range(14):
        frac = (k + 0.5) / 14.0
        y_o = -0.32 + frac * 0.76
        r_o = 0.31 * (1.0 - frac * 0.82) + 0.02
        ang = k * 2.25 + rng.uniform(-0.15, 0.15)
        cx = offset_x + r_o * np.cos(ang)
        cz = offset_z + r_o * np.sin(ang)
        u = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        v = np.linspace(-0.5, 0.5, 3)
        U, V = np.meshgrid(u, v)
        rr = 0.028 * np.cos(V * np.pi)
        ox = cx + rr * np.cos(U)
        oy = y_o + 0.028 * np.sin(V * np.pi)
        oz = cz + rr * np.sin(U)
        orn_pts.append(np.stack([ox, oy, oz], axis=-1).reshape(-1, 3))
        mat_o = MAT_ORNAMENT_RED if k % 2 == 0 else MAT_ORNAMENT_GOLD
        orn_mats.append(np.full(ox.size, mat_o, dtype=np.int32))

    p_orn = np.vstack(orn_pts)
    n_orn = np.tile([0.0, 0.2, -1.0], (len(p_orn), 1))
    pts.append(p_orn); norms.append(n_orn)
    mats.append(np.concatenate(orn_mats))
    parts.append(np.full(len(p_orn), 35, dtype=np.int32))

    star_pos = np.array([offset_x, 0.57, offset_z], dtype=np.float32)
    star_pts = [star_pos]
    for a in np.linspace(0, 2 * np.pi, 5, endpoint=False) + np.pi / 2:
        for d in np.linspace(0.01, 0.065, 5):
            star_pts.append(star_pos + np.array([d * np.cos(a), d * np.sin(a), 0.0]))
            star_pts.append(star_pos + np.array([d * np.cos(a) * 0.5, d * np.sin(a) * 0.5, 0.015]))
            star_pts.append(star_pos + np.array([d * np.cos(a) * 0.5, d * np.sin(a) * 0.5, -0.015]))
    p_st = np.array(star_pts, dtype=np.float32)
    n_st = np.tile([0.0, 0.0, -1.0], (len(p_st), 1))
    pts.append(p_st); norms.append(n_st)
    mats.append(np.full(len(p_st), MAT_STAR, dtype=np.int32))
    parts.append(np.full(len(p_st), 36, dtype=np.int32))

    return (
        np.vstack(pts).astype(np.float32),
        np.vstack(norms).astype(np.float32),
        np.concatenate(mats),
        np.concatenate(parts),
        star_pos,
    )


def build_cabin(offset_x=0.25, offset_z=-0.02):
    """Creates a cozy 3D snow-roofed cabin with a glowing window and chimney."""
    pts, norms, mats, parts = [], [], [], []
    w, h, d = 0.22, 0.19, 0.20
    y0 = -0.49

    walls = [
        ("x", "y", -d / 2, [0, 0, -1], 40),
        ("x", "y", d / 2, [0, 0, 1], 41),
        ("z", "y", -w / 2, [-1, 0, 0], 42),
        ("z", "y", w / 2, [1, 0, 0], 43),
    ]
    for ax1, ax2, fixed, norm, pid in walls:
        u = np.linspace(-w / 2 if ax1 == "x" else -d / 2, w / 2 if ax1 == "x" else d / 2, 34)
        v = np.linspace(y0, y0 + h, 28)
        U, V = np.meshgrid(u, v)
        coords = np.zeros((U.size, 3), dtype=np.float32)
        if ax1 == "x":
            coords[:, 0] = U.ravel() + offset_x
            coords[:, 1] = V.ravel()
            coords[:, 2] = fixed + offset_z
        else:
            coords[:, 0] = fixed + offset_x
            coords[:, 1] = V.ravel()
            coords[:, 2] = U.ravel() + offset_z
        pts.append(coords)
        norms.append(np.tile(norm, (len(coords), 1)))
        wall_mats = np.full(len(coords), MAT_CABIN_WALL, dtype=np.int32)
        if pid == 40:
            win = (np.abs(U.ravel()) > 0.009) & (np.abs(U.ravel()) < 0.065) & (V.ravel() > y0 + 0.035) & (V.ravel() < y0 + 0.15)
            wall_mats[win] = MAT_WINDOW
        elif pid in (42, 43):
            win = (np.abs(U.ravel()) < 0.04) & (V.ravel() > y0 + 0.06) & (V.ravel() < y0 + 0.13)
            wall_mats[win] = MAT_WINDOW
        mats.append(wall_mats)
        parts.append(np.full(len(coords), pid, dtype=np.int32))

    roof_h = 0.14
    for side in (-1, 1):
        s = np.linspace(0, 1, 10)
        z_r = np.linspace(-d / 2 - 0.025, d / 2 + 0.025, 14)
        S, Z = np.meshgrid(s, z_r)
        rx = offset_x + side * (w / 2 + 0.03) * (1.0 - S)
        ry = y0 + h + roof_h * S
        rz = offset_z + Z
        p_rf = np.stack([rx, ry, rz], axis=-1).reshape(-1, 3)
        n_rf = np.tile([side * 0.65, 0.76, 0.0], (len(p_rf), 1))
        pts.append(p_rf); norms.append(n_rf)
        mats.append(np.full(len(p_rf), MAT_CABIN_ROOF, dtype=np.int32))
        parts.append(np.full(len(p_rf), 44 + (0 if side < 0 else 1), dtype=np.int32))

    cx, cz = offset_x + 0.06, offset_z + 0.03
    th = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    vy = np.linspace(y0 + h + 0.04, y0 + h + 0.18, 6)
    T, V = np.meshgrid(th, vy)
    p_ch = np.stack([0.028 * np.cos(T) + cx, V, 0.028 * np.sin(T) + cz], axis=-1).reshape(-1, 3)
    n_ch = np.stack([np.cos(T), np.zeros_like(T), np.sin(T)], axis=-1).reshape(-1, 3)
    pts.append(p_ch); norms.append(n_ch)
    mats.append(np.full(len(p_ch), MAT_BASE_WOOD, dtype=np.int32))
    parts.append(np.full(len(p_ch), 46, dtype=np.int32))
    chimney_top = np.array([cx, y0 + h + 0.19, cz], dtype=np.float32)

    return (
        np.vstack(pts).astype(np.float32),
        np.vstack(norms).astype(np.float32),
        np.concatenate(mats),
        np.concatenate(parts),
        chimney_top,
    )


# ==============================================================================
# Particle Systems (Snow, Smoke, Background Stars)
# ==============================================================================
class SnowSystem:
    def __init__(self, count=190, seed=7):
        rng = np.random.default_rng(seed)
        self.count = count
        r = GLOBE_RADIUS * 0.84 * np.cbrt(rng.random(count))
        cos_p = rng.uniform(-0.55, 0.96, count)
        sin_p = np.sqrt(np.maximum(0.0, 1.0 - cos_p**2))
        th = rng.uniform(0, 2 * np.pi, count)
        self.base_pos = np.stack(
            [r * sin_p * np.cos(th), GLOBE_CENTER_Y + r * cos_p, r * sin_p * np.sin(th)],
            axis=-1,
        ).astype(np.float32)
        self.speed = rng.uniform(0.14, 0.28, count).astype(np.float32)
        self.phase = rng.uniform(0, 2 * np.pi, count).astype(np.float32)
        self.size = rng.uniform(0.35, 1.0, count).astype(np.float32)

    def sample(self, t, manual_gust_t=-99.0):
        swirl = 0.0
        for gt in list(GUST_TIMES) + [manual_gust_t]:
            dt = t - gt
            if 0.0 <= dt <= 3.6:
                swirl = max(swirl, np.sin(np.pi * dt / 3.6) ** 1.3)

        p = self.base_pos.copy()
        y_min, y_max = -0.46, GLOBE_CENTER_Y + GLOBE_RADIUS * 0.84
        span = y_max - y_min
        fall_t = max(0.0, t - T_SNOW[0])
        fall_offset = (fall_t * self.speed) % span
        p[:, 1] = y_max - ((y_max - p[:, 1] + fall_offset) % span)

        p[:, 0] += 0.04 * np.sin(t * 1.4 + self.phase)
        p[:, 2] += 0.04 * np.cos(t * 1.1 + self.phase)

        if swirl > 0.01:
            ang = swirl * (3.8 + 1.5 * np.sin(self.phase))
            ca, sa = np.cos(ang), np.sin(ang)
            nx = p[:, 0] * ca - p[:, 2] * sa
            nz = p[:, 0] * sa + p[:, 2] * ca
            p[:, 0], p[:, 2] = nx, nz
            p[:, 1] += swirl * 0.18 * np.sin(self.phase + t * 4.0)

        rel = p - np.array([0.0, GLOBE_CENTER_Y, 0.0], dtype=np.float32)
        dist = np.linalg.norm(rel, axis=1, keepdims=True)
        max_r = GLOBE_RADIUS * 0.86
        over = dist > max_r
        p = np.where(over, np.array([0.0, GLOBE_CENTER_Y, 0.0]) + rel / (dist + 1e-6) * max_r, p)
        return p, self.size


class BgStars:
    def __init__(self, count=150, seed=99):
        rng = np.random.default_rng(seed)
        self.x = rng.uniform(0.04, 0.96, count)
        self.y = rng.uniform(0.04, 0.90, count)
        dist = np.hypot(self.x - 0.5, self.y - 0.46)
        keep = dist > 0.33
        self.x, self.y = self.x[keep], self.y[keep]
        self.phase = rng.uniform(0, 2 * np.pi, len(self.x))
        self.freq = rng.uniform(1.6, 3.8, len(self.x))


# ==============================================================================
# Camera & Scene Assembly
# ==============================================================================
def rotate_y(p, angle):
    ca, sa = np.cos(angle), np.sin(angle)
    x = p[:, 0] * ca - p[:, 2] * sa
    z = p[:, 0] * sa + p[:, 2] * ca
    return np.stack([x, p[:, 1], z], axis=-1)


def camera_transform(p, t):
    yaw = 0.28 * np.sin(t * 0.45)
    pitch = 0.18 + 0.04 * np.sin(t * 0.35)
    p1 = rotate_y(p, yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    y = p1[:, 1] * cp - p1[:, 2] * sp
    z = p1[:, 1] * sp + p1[:, 2] * cp + 3.05
    return p1[:, 0], y, z


def outline_char(gx, gy):
    ax, ay = np.abs(gx), np.abs(gy)
    c = np.where(
        ax > 2 * ay,
        ord("|") - CHAR_OFFSET,
        np.where(
            ay > 2 * ax,
            np.where(gy > 0, ord("_") - CHAR_OFFSET, ord("-") - CHAR_OFFSET),
            np.where(gx * gy > 0, ord("/") - CHAR_OFFSET, ord("\\") - CHAR_OFFSET),
        ),
    )
    return np.where((ax + ay) == 0, ord("+") - CHAR_OFFSET, c)


def draw_star_flare(char, col, cy, cx, reach, rgb, strength=1.0):
    rows, cols = char.shape
    for dist in range(1, reach + 1):
        fade = (1.0 - dist / (reach + 1)) * strength
        arms = [(0, 1, "-"), (0, -1, "-"), (1, 0, "|"), (-1, 0, "|")]
        if dist <= reach // 2:
            arms += [(1, 1, "\\"), (-1, -1, "\\"), (1, -1, "/"), (-1, 1, "/")]
        for dy, dx, stroke in arms:
            yy = cy + dy * dist
            xx = cx + dx * dist * (2 if dy == 0 else 1)
            k = fade * (0.7 if dx and dy else 1.0)
            if 0 <= yy < rows and 0 <= xx < cols and col[yy, xx].max() < k:
                char[yy, xx] = ord(stroke) - CHAR_OFFSET
                col[yy, xx] = rgb * k
    if 0 <= cy < rows and 0 <= cx < cols:
        char[cy, cx] = ord("*") - CHAR_OFFSET
        col[cy, cx] = np.clip(rgb * 1.35 * strength, 0.0, 1.4)


class SnowGlobeScene:
    def __init__(self):
        self.base = build_base()
        self.ground = build_snow_ground()
        self.tree = build_pine_tree()
        # the cabin is enlarged around its footing so the windows read on a phone
        cp, cn, cm, cpid, chim = build_cabin()
        foot = np.array([0.25, -0.50, -0.02], dtype=np.float32)
        grow = lambda q: ((q - foot) * 1.38 + foot + np.array([0.07, 0.0, -0.06])).astype(np.float32)
        self.cabin = (grow(cp), cn, cm, cpid, grow(np.asarray(chim)))
        self.snow = SnowSystem()
        self.bg_stars = BgStars()

    def _paint_light(self, t, char, col, steady, body, cols, rows, cw, ch):
        """Colours the background of each cell and draws the glass over the scene."""
        height = rows * ch
        px = (np.arange(cols)[None, :] + 0.5) * cw
        py = (np.arange(rows)[:, None] + 0.5) * ch

        def project(point):
            x, y, z = camera_transform(np.asarray([point], dtype=np.float32), t)
            k = FOCAL * 0.5 / z[0] * height
            return cols * cw * 0.5 + x[0] * k, CENTER_Y * height - y[0] * k, z[0]

        def halo(point_xy, radius):
            d2 = (px - point_xy[0]) ** 2 + (py - point_xy[1]) ** 2
            return np.exp(-d2 / radius**2)

        gx, gy, gz = project((0.0, GLOBE_CENTER_Y, 0.0))
        radius = FOCAL * 0.5 * GLOBE_RADIUS / np.sqrt(gz**2 - GLOBE_RADIUS**2) * height
        nx, ny = (px - gx) / radius, (py - gy) / radius
        r = np.hypot(nx, ny)

        # sky: deep navy gradient with a soft halo behind the globe
        v = np.broadcast_to(py / height, (rows, cols))[..., None]
        bg = np.array([0.008, 0.012, 0.040]) * (1 - v) + np.array([0.020, 0.045, 0.085]) * v
        bg = bg + np.exp(-((r - 1.0) / 0.28) ** 2)[..., None] * np.array([0.012, 0.030, 0.065])

        # the glass closes from the bottom up
        g_dome = progress(t, *T_DOME)
        base_top = project((0.0, -0.49, -0.50))[1]
        closed = (py >= gy + radius - 2.0 * radius * g_dome) & (py < base_top)
        inside = (r < 1.0) & closed

        # night air inside the glass, brighter toward the rim (fresnel)
        fres = np.clip(r, 0.0, 1.0) ** 6
        air = np.array([0.018, 0.040, 0.095]) + fres[..., None] * np.array([0.050, 0.130, 0.220])
        bg = np.where(inside[..., None], air, bg)

        # warm light spilling from the cabin windows, and from the tree star
        if progress(t, *T_SCENE) > 0.5:
            cp, _, cm, _, _ = self.cabin
            win = cp[cm == MAT_WINDOW].mean(axis=0)
            wx, wy, _ = project(win)
            flicker = 0.92 + 0.08 * np.sin(t * 7.0) * np.sin(t * 3.1)
            warm = halo((wx, wy), radius * 0.18) * 0.46 + halo((wx, wy + radius * 0.10), radius * 0.50) * 0.17
            bg = bg + (warm * flicker * inside)[..., None] * np.array([1.0, 0.52, 0.14])
        if progress(t, *T_DECOR) > 0.4:
            sx, sy, _ = project(self.tree[4])
            bg = bg + (halo((sx, sy), radius * 0.15) * 0.22)[..., None] * np.array([1.0, 0.82, 0.35])

        # tinted cell backgrounds give the solid pieces some volume
        bg = bg + col * (body * 0.17)[..., None]

        # rim: strokes follow the curve, lit from the upper left
        ang = np.arctan2(-ny, nx)
        rim = (np.abs(r - 0.985) < 0.5 * ch / radius) & closed & ~body
        tx, ty = -ny, nx
        stroke = np.where(
            np.abs(ty) > 2 * np.abs(tx), ord("|"),
            np.where(np.abs(tx) > 2 * np.abs(ty), np.where(ny < 0, ord("-"), ord("_")),
                     np.where(tx * ty > 0, ord("\\"), ord("/")))) - CHAR_OFFSET
        key = 0.5 + 0.5 * np.cos(ang - 2.35)
        back = np.exp(-((ang + 0.65) / 0.55) ** 2)
        shine = np.clip(0.45 + 0.55 * key**2 + 0.35 * back, 0.0, 1.0)
        rim_rgb = np.array([0.55, 0.82, 1.0]) * shine[..., None]
        char[rim] = stroke[rim]
        col[rim] = rim_rgb[rim]
        steady[rim] = True

        # reflections: a long crescent upper left, a short one lower right
        def crescent(mid_r, thick, mid_ang, span):
            da = np.angle(np.exp(1j * (ang - mid_ang)))
            return np.exp(-((r - mid_r) / thick) ** 2 - (da / span) ** 4)

        glint = (crescent(0.86, 0.035, 2.45, 0.42) + crescent(0.89, 0.025, -0.75, 0.22) * 0.55
                 + halo((gx - radius * 0.40, gy - radius * 0.70), radius * 0.045) * 0.9)
        glint = glint * inside
        bg = bg + (glint * 0.26)[..., None] * np.array([0.70, 0.86, 1.0])
        mark = (glint > 0.45) & ~body
        char[mark] = stroke[mark]
        col[mark] = np.array([0.92, 0.97, 1.0]) * np.clip(glint[mark], 0.0, 1.0)[:, None]
        steady[mark] = True
        return bg

    def render_frame(self, t, cols, rows, cw, ch, manual_gust_t=-99.0):
        char = np.zeros((rows, cols), dtype=np.int32)
        col = np.zeros((rows, cols, 3), dtype=np.float32)
        steady = np.zeros((rows, cols), dtype=bool)
        aspect = (cols * cw) / max(rows * ch, 1)

        # 1. Twinkling background stars
        for sx_n, sy_n, ph, fr in zip(self.bg_stars.x, self.bg_stars.y, self.bg_stars.phase, self.bg_stars.freq):
            b = 0.25 + 0.75 * max(0.0, np.sin(t * fr + ph)) ** 2
            ix, iy = int(sx_n * cols), int(sy_n * rows)
            if 0 <= iy < rows and 0 <= ix < cols:
                char[iy, ix] = ord("*" if b > 0.75 else ("+" if b > 0.45 else ".")) - CHAR_OFFSET
                col[iy, ix] = PALETTE[MAT_BG_STAR] * b

        # 2. Collect solid scene geometry according to timeline
        pts_l, nrm_l, mat_l, prt_l, fl_l = [], [], [], [], []

        g_base = progress(t, *T_BASE)
        if g_base > 0.01:
            bp, bn, bm, bpid = self.base
            y_cut = -0.90 + g_base * 0.40
            m = bp[:, 1] <= y_cut
            flash = np.clip(1.0 - abs(bp[m, 1] - y_cut) / 0.08, 0.0, 1.0) * (1.0 - g_base)
            pts_l.append(bp[m]); nrm_l.append(bn[m]); mat_l.append(bm[m]); prt_l.append(bpid[m]); fl_l.append(flash)

        g_sc = progress(t, *T_SCENE)
        if g_sc > 0.01:
            gp, gn, gm, gpid = self.ground
            r_g = np.hypot(gp[:, 0], gp[:, 2])
            mg = r_g <= g_sc * GLOBE_RADIUS * 0.88
            pts_l.append(gp[mg]); nrm_l.append(gn[mg]); mat_l.append(gm[mg]); prt_l.append(gpid[mg])
            fl_l.append(np.zeros(mg.sum(), dtype=np.float32))

            tp, tn, tm, tpid, star_pos = self.tree
            is_decor = (tm == MAT_ORNAMENT_RED) | (tm == MAT_ORNAMENT_GOLD) | (tm == MAT_STAR)
            y_tree_cut = -0.52 + g_sc * 1.12
            mt = (~is_decor) & (tp[:, 1] <= y_tree_cut)
            fl_t = np.clip(1.0 - abs(tp[mt, 1] - y_tree_cut) / 0.10, 0.0, 1.0) * (1.0 - g_sc)
            pts_l.append(tp[mt]); nrm_l.append(tn[mt]); mat_l.append(tm[mt]); prt_l.append(tpid[mt]); fl_l.append(fl_t)

            cp, cn, cm, cpid, chim_top = self.cabin
            y_cab_cut = -0.51 + g_sc * 0.60
            mc = cp[:, 1] <= y_cab_cut
            fl_c = np.clip(1.0 - abs(cp[mc, 1] - y_cab_cut) / 0.08, 0.0, 1.0) * (1.0 - g_sc)
            pts_l.append(cp[mc]); nrm_l.append(cn[mc]); mat_l.append(cm[mc]); prt_l.append(cpid[mc]); fl_l.append(fl_c)

            g_dec = progress(t, *T_DECOR)
            if g_dec > 0.01:
                md = is_decor
                fl_d = np.full(md.sum(), max(0.0, 1.0 - (t - T_DECOR[0]) / 0.75), dtype=np.float32)
                pts_l.append(tp[md]); nrm_l.append(tn[md]); mat_l.append(tm[md]); prt_l.append(tpid[md]); fl_l.append(fl_d)

        depth = np.full((rows, cols), 99.0, dtype=np.float32)
        part = np.full((rows, cols), -1, dtype=np.int32)
        body = np.zeros((rows, cols), dtype=bool)

        if pts_l:
            P = np.vstack(pts_l)
            N = np.vstack(nrm_l)
            M = np.concatenate(mat_l)
            K = np.concatenate(prt_l)
            F = np.concatenate(fl_l)

            x, y, z = camera_transform(P, t)
            zz = np.maximum(z, 0.2)
            sx = (0.5 + x / zz * FOCAL * 0.5 / aspect) * cols
            sy = (CENTER_Y - y / zz * FOCAL * 0.5) * rows
            ix, iy = sx.astype(np.int32), sy.astype(np.int32)
            ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (z > 0.2)

            order = np.argsort(-z[ok])
            idx = np.flatnonzero(ok)[order]
            ix, iy = ix[idx], iy[idx]

            light_dir = np.array([-0.45, 0.65, -0.60], dtype=np.float32)
            light_dir /= np.linalg.norm(light_dir)
            lum = np.clip(0.32 + 0.68 * np.maximum(0.0, N[idx] @ light_dir), 0.15, 1.0)
            lum = np.where(M[idx] == MAT_WINDOW, 1.0, lum)
            lum = np.where(M[idx] == MAT_STAR, 1.0, lum)

            rgb = PALETTE[M[idx]] * (1.0 - F[idx, None]) + WHITE * F[idx, None]

            depth_grid = np.full((rows, cols), 99.0, dtype=np.float32)
            lum_grid = np.zeros((rows, cols), dtype=np.float32)
            rgb_grid = np.zeros((rows, cols, 3), dtype=np.float32)

            part[iy, ix] = K[idx]
            depth_grid[iy, ix] = z[idx]
            lum_grid[iy, ix] = lum
            rgb_grid[iy, ix] = rgb
            mat_grid = np.full((rows, cols), -1, dtype=np.int32)
            mat_grid[iy, ix] = M[idx]
            depth = depth_grid
            body = part >= 0

            pp = np.pad(part, 1, constant_values=-1)
            pd = np.pad(depth, 1, constant_values=99.0)
            edge = np.zeros_like(body)
            gx = np.zeros((rows, cols), dtype=np.float32)
            gy = np.zeros((rows, cols), dtype=np.float32)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = pp[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
                    nz = pd[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
                    out = body & ((nb < 0) | ((nb != part) & (nz > depth + 0.08)))
                    gx += dx * out
                    gy += dy * out
                    if dx == 0 or dy == 0:
                        edge |= out

            rr, cc = np.mgrid[0:rows, 0:cols]
            h = (rr * 7919 + cc * 104729) % 9973
            lvl = np.clip((lum_grid * 3.4).astype(np.int32), 0, 3)
            fill_c = FILL_TABLE[lvl, (h + (t * 3.5 + h % 9).astype(np.int32)) % 12]

            c_body = np.where(edge, outline_char(gx, gy), fill_c)
            bright = np.where(edge, np.maximum(0.85, lum_grid), 0.45 + 0.65 * lum_grid)

            # calm textures on the cabin so its shape and windows stand out
            wall = (mat_grid == MAT_CABIN_WALL) & ~edge
            roof = (mat_grid == MAT_CABIN_ROOF) & ~edge
            window = mat_grid == MAT_WINDOW
            c_body = np.where(wall, ord("=") - CHAR_OFFSET, c_body)
            c_body = np.where(roof, np.where(h % 4 == 0, ord("^"), ord("~")) - CHAR_OFFSET, c_body)
            c_body = np.where(window, ord("#") - CHAR_OFFSET, c_body)
            bright = np.where(wall, bright * 0.62, np.where(window, 1.3, bright))
            char = np.where(body, c_body, char)
            col = np.where(body[..., None], rgb_grid * bright[..., None], col)
            steady |= body

        # 3. Falling 3D snowflakes & chimney smoke ONLY AFTER the glass dome closes
        g_snow = progress(t, *T_SNOW)
        if g_snow > 0.01:
            sp, s_size = self.snow.sample(t, manual_gust_t)
            sx_w, sy_w, sz_w = camera_transform(sp, t)
            ix = ((0.5 + sx_w / np.maximum(sz_w, 0.2) * FOCAL * 0.5 / aspect) * cols).astype(np.int32)
            iy = ((CENTER_Y - sy_w / np.maximum(sz_w, 0.2) * FOCAL * 0.5) * rows).astype(np.int32)
            m = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (sz_w > 0.2)
            ix, iy, sz_w, ss = ix[m], iy[m], sz_w[m], s_size[m]
            front = ~body[iy, ix] | (sz_w < depth[iy, ix] - 0.03)
            ix, iy, ss = ix[front], iy[front], ss[front]
            char[iy, ix] = np.where(ss > 0.72, ord("*") - CHAR_OFFSET, np.where(ss > 0.48, ord("+") - CHAR_OFFSET, ord(".") - CHAR_OFFSET))
            col[iy, ix] = PALETTE[MAT_SNOWFLAKE] * (0.45 + 0.65 * ss[:, None]) * g_snow

            _, _, _, _, chim_top = self.cabin
            for k in range(7):
                age = ((t * 0.55 + k / 7.0) % 1.0)
                sm_p = np.array([[
                    chim_top[0] + 0.04 * np.sin(t * 2.0 + k),
                    chim_top[1] + age * 0.26,
                    chim_top[2] + 0.02 * np.cos(t * 1.5 + k),
                ]], dtype=np.float32)
                smx, smy, smz = camera_transform(sm_p, t)
                qx = int((0.5 + smx[0] / max(smz[0], 0.2) * FOCAL * 0.5 / aspect) * cols)
                qy = int((CENTER_Y - smy[0] / max(smz[0], 0.2) * FOCAL * 0.5) * rows)
                if 0 <= qy < rows and 0 <= qx < cols and (not body[qy, qx] or smz[0] < depth[qy, qx]):
                    fade = (1.0 - age) * 0.7 * g_snow
                    char[qy, qx] = ord("o" if age < 0.45 else ".") - CHAR_OFFSET
                    col[qy, qx] = PALETTE[MAT_SMOKE] * fade

        # 4. Night sky, glass sphere with reflections and warm cabin light
        bg = self._paint_light(t, char, col, steady, body, cols, rows, cw, ch)

        # 5. Star flare on top of the pine tree
        if progress(t, *T_DECOR) > 0.4:
            _, _, _, _, star_pos = self.tree
            stx, sty, stz = camera_transform(star_pos[None, :], t)
            scx = int((0.5 + stx[0] / max(stz[0], 0.2) * FOCAL * 0.5 / aspect) * cols)
            scy = int((CENTER_Y - sty[0] / max(stz[0], 0.2) * FOCAL * 0.5) * rows)
            pulse = 0.85 + 0.35 * np.sin(t * 4.5)
            draw_star_flare(char, col, scy, scx, reach=4, rgb=PALETTE[MAT_STAR], strength=pulse)

        # 6. Typed message cleanly below the pedestal base
        if t >= T_MSG:
            n_chars = min(len(MESSAGE), int((t - T_MSG) * 12.0) + 1)
            msg = MESSAGE[:n_chars]
            my = int(rows * 0.915)
            mx0 = max(0, (cols - len(MESSAGE)) // 2)
            for i, ch_m in enumerate(msg):
                if ch_m == " ":
                    continue
                xx = mx0 + i
                if 0 <= xx < cols:
                    char[my, xx] = ord(ch_m) - CHAR_OFFSET
                    is_heart = ch_m in ("<", "3") and MESSAGE.endswith("<3") and i >= len(MESSAGE) - 2
                    if is_heart:
                        beat = 0.8 + 0.45 * abs(np.sin(t * 4.2))
                        col[my, xx] = np.array([1.0, 0.22, 0.35], dtype=np.float32) * beat
                    else:
                        col[my, xx] = PALETTE[MAT_BASE_GOLD] * 1.1
                    steady[my, xx] = True

        return char, np.clip(col, 0.0, 1.35), steady, np.clip(bg, 0.0, 1.0)


# ==============================================================================
# Scrolling Source Code Panel (Bottom of 9:16 Reels Frame)
# ==============================================================================
KEYWORDS = {
    "def", "class", "return", "for", "in", "if", "elif", "else", "import",
    "from", "as", "and", "or", "not", "True", "False", "None", "while",
}


class CodeScroller:
    def __init__(self, width, height, font_px):
        self.width = width
        self.height = height
        self.font = pygame.font.SysFont("consolas,dejavusansmono,monospace", font_px)
        self.line_h = max(int(font_px * 1.45), 14)

        # Load real snippets from this script
        try:
            raw_lines = Path(__file__).read_text(encoding="utf-8").splitlines()
        except OSError:
            raw_lines = ["def render_frame(t):", "    return snow_globe(t)"]

        # Pick clean, readable lines starting from geometry/scene code
        start_idx = 0
        for i, ln in enumerate(raw_lines):
            if ln.startswith("def build_pine_tree"):
                start_idx = i
                break
        self.lines = [ln[:86] for ln in raw_lines[start_idx:] if ln.strip()][: round(2.0 * LOOP_DURATION)]
        if not self.lines:
            self.lines = ["def snow_globe(): pass"]

        self.line_surfs = [self._render_line(ln) for ln in self.lines]
        self.total_h = len(self.line_surfs) * self.line_h

        # Top & bottom fade masks so code glides in/out smoothly
        self.fade_h = max(36, height // 6)
        self.top_fade = self._make_fade(self.fade_h, top_to_bottom=True)
        self.bot_fade = self._make_fade(self.fade_h, top_to_bottom=False)
        self.header_font = pygame.font.SysFont("consolas,dejavusansmono,monospace", max(11, font_px - 1))

    def _make_fade(self, h, top_to_bottom=True):
        surf = pygame.Surface((self.width, h), pygame.SRCALPHA)
        for y in range(h):
            alpha = int(255 * (1.0 - y / h)) if top_to_bottom else int(255 * (y / h))
            pygame.draw.line(surf, (4, 6, 12, alpha), (0, y), (self.width, y))
        return surf

    def _render_line(self, text):
        surf = pygame.Surface((self.width - 32, self.line_h), pygame.SRCALPHA)
        stripped = text.lstrip()
        if stripped.startswith("#"):
            txt = self.font.render(text, True, (92, 112, 138))
            surf.blit(txt, (0, 0))
            return surf

        x = 0
        tokens = re.split(r"(\s+|#.*$|\".*?\"|'.*?'|[()\[\]{}.,:=+\-*/<>])", text)
        for tok in tokens:
            if not tok:
                continue
            if tok.startswith("#"):
                c = (92, 112, 138)
            elif tok.startswith('"') or tok.startswith("'"):
                c = (210, 175, 105)
            elif tok in KEYWORDS:
                c = (115, 195, 245)
            elif tok.replace(".", "", 1).isdigit():
                c = (155, 220, 145)
            elif tok in ("(", ")", "[", "]", "{", "}", ":", "=", "+", "-", "*", "/"):
                c = (145, 160, 185)
            else:
                c = (175, 190, 212)
            rendered = self.font.render(tok, True, c)
            surf.blit(rendered, (x, 0))
            x += rendered.get_width()
            if x >= self.width - 40:
                break
        return surf

    def draw(self, target_surf, t):
        panel = pygame.Surface((self.width, self.height))
        panel.fill((4, 6, 12))

        # Subtle top divider + minimal terminal tab
        pygame.draw.line(panel, (36, 52, 74), (24, 0), (self.width - 24, 0), 1)
        header_h = self.line_h + 10
        dot_y = header_h // 2
        pygame.draw.circle(panel, (180, 75, 75), (34, dot_y), 4)
        pygame.draw.circle(panel, (195, 160, 75), (48, dot_y), 4)
        pygame.draw.circle(panel, (75, 165, 105), (62, dot_y), 4)
        title = self.header_font.render("snow_globe.py", True, (115, 135, 160))
        panel.blit(title, (78, (header_h - title.get_height()) // 2))

        status = self.header_font.render(f"running · {FPS} fps", True, (115, 135, 160))
        panel.blit(status, (self.width - 24 - status.get_width(), (header_h - status.get_height()) // 2))

        # Smooth scroll strictly clipped below the header bar
        view_y = header_h + 6
        panel.set_clip(pygame.Rect(0, view_y, self.width, self.height - view_y))
        scroll_px = (t % LOOP_DURATION) / LOOP_DURATION * self.total_h
        y_cursor = view_y - scroll_px
        while y_cursor < self.height:
            for lsurf in self.line_surfs:
                if y_cursor + self.line_h > view_y and y_cursor < self.height:
                    panel.blit(lsurf, (24, int(y_cursor)))
                y_cursor += self.line_h
                if y_cursor >= self.height:
                    break

        panel.blit(self.top_fade, (0, view_y))
        panel.blit(self.bot_fade, (0, self.height - self.fade_h))
        panel.set_clip(None)
        target_surf.blit(panel, (0, target_surf.get_height() - self.height))


# ==============================================================================
# Pygame Atlas & Bloom Renderer
# ==============================================================================
class AsciiRenderer:
    def __init__(self, width=1080, height=1180, font_px=18):
        self.width = width
        self.height = height
        self.font = pygame.font.SysFont("consolas,dejavusansmono,monospace", font_px)
        self.cw, self.ch = self.font.size("M")
        self.cols = width // self.cw
        self.rows = height // self.ch

        self.glyphs = [None] * 95
        for code in range(32, 127):
            surf = self.font.render(chr(code), True, (255, 255, 255))
            self.glyphs[code - 32] = surf.convert_alpha()

        self.canvas = pygame.Surface((width, height))
        self.trail = pygame.Surface((width, height))
        self.trail.fill((0, 0, 0))

    def render(self, char, col, steady, bg=None):
        fade = pygame.Surface((self.width, self.height))
        fade.fill((0, 0, 0))
        fade.set_alpha(165)
        self.trail.blit(fade, (0, 0))

        self.canvas.fill((0, 0, 0))
        nz_y, nz_x = np.nonzero(char)
        for y, x in zip(nz_y, nz_x):
            g_idx = int(char[y, x])
            if 0 <= g_idx < len(self.glyphs):
                glyph = self.glyphs[g_idx].copy()
                rgb = np.clip(col[y, x] * 255.0, 0, 255).astype(np.uint8)
                glyph.fill(rgb, special_flags=pygame.BLEND_MULT)
                pos = (x * self.cw, y * self.ch)
                self.canvas.blit(glyph, pos)
                if not steady[y, x]:
                    self.trail.blit(glyph, pos)

        out = self.trail.copy()
        out.blit(self.canvas, (0, 0), special_flags=pygame.BLEND_MAX)

        glow1 = pygame.transform.smoothscale(out, (self.width // 4, self.height // 4))
        glow1 = pygame.transform.smoothscale(glow1, (self.width, self.height))
        glow2 = pygame.transform.smoothscale(out, (self.width // 8, self.height // 8))
        glow2 = pygame.transform.smoothscale(glow2, (self.width, self.height))

        glow1.set_alpha(105)
        glow2.set_alpha(80)
        out.blit(glow1, (0, 0), special_flags=pygame.BLEND_ADD)
        out.blit(glow2, (0, 0), special_flags=pygame.BLEND_ADD)
        if bg is not None:
            rows, cols = bg.shape[:2]
            small = pygame.surfarray.make_surface((bg.swapaxes(0, 1) * 255).astype(np.uint8))
            soft = pygame.transform.smoothscale(small, (self.width, self.height))
            out.blit(soft, (0, 0), special_flags=pygame.BLEND_ADD)
        return out


# ==============================================================================
# Main Loop & High-Quality Reels MP4 Export
# ==============================================================================
def build_composite(width, height, font_px_globe, font_px_code):
    globe_h = int(height * 0.70)
    code_h = height - globe_h
    renderer = AsciiRenderer(width, globe_h, font_px=font_px_globe)
    scroller = CodeScroller(width, code_h, font_px=font_px_code)
    scene = SnowGlobeScene()
    return renderer, scroller, scene


def export_video(output_path, width=1080, height=1920):
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("Erro: 'ffmpeg' nao encontrado no PATH. Instale o ffmpeg ou grave a janela.")
        sys.exit(1)

    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    renderer, scroller, scene = build_composite(width, height, font_px_globe=18, font_px_code=17)
    frame_buf = pygame.Surface((width, height))

    total_frames = int(LOOP_DURATION * FPS)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        "-crf", "14",
        output_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    print(f"Renderizando {total_frames} frames em {width}x{height} (Reels HD) para {output_path}...")
    for f in range(total_frames):
        t = f / FPS
        frame = scene.render_frame(t, renderer.cols, renderer.rows, renderer.cw, renderer.ch)
        globe_surf = renderer.render(*frame)
        frame_buf.blit(globe_surf, (0, 0))
        scroller.draw(frame_buf, t)
        proc.stdin.write(pygame.image.tostring(frame_buf, "RGB"))
        if (f + 1) % 30 == 0 or f + 1 == total_frames:
            print(f"  {f + 1}/{total_frames} frames")

    proc.stdin.close()
    proc.wait()
    pygame.quit()
    print(f"Video salvo em: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Globo de Neve 3D em ASCII (Reels 9:16)")
    parser.add_argument("--export", metavar="ARQUIVO.mp4", help="Exporta MP4 vertical 1080x1920 em alta qualidade")
    args = parser.parse_args()

    if args.export:
        export_video(args.export)
        return

    pygame.init()
    # 540x960 preview (exact 9:16 Reels proportions, fits comfortably on desktop monitors)
    width, height = 540, 960
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Globo de Neve 3D (9:16) — Space: Pausar | G: Neve | S: Print | Esc: Sair")
    clock = pygame.time.Clock()

    renderer, scroller, scene = build_composite(width, height, font_px_globe=10, font_px_code=10)

    t = 0.0
    paused = False
    manual_gust_t = -99.0
    last = time.perf_counter()

    while True:
        now = time.perf_counter()
        dt = min(now - last, 0.1)
        last = now

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    t = 0.0
                    manual_gust_t = -99.0
                    renderer.trail.fill((0, 0, 0))
                elif event.key == pygame.K_g:
                    manual_gust_t = t
                elif event.key == pygame.K_s:
                    fname = f"globo_de_neve_reels_{int(time.time())}.png"
                    pygame.image.save(screen, fname)
                    print(f"Screenshot salva: {fname}")

        if not paused:
            t = (t + dt) % LOOP_DURATION

        frame = scene.render_frame(t, renderer.cols, renderer.rows, renderer.cw, renderer.ch, manual_gust_t)
        globe_surf = renderer.render(*frame)
        screen.blit(globe_surf, (0, 0))
        scroller.draw(screen, t)
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()