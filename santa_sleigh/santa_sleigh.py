"""
3D Santa Sleigh & Reindeer in ASCII — Reels / Vertical 9:16 Edition
Interactive real-time 3D ASCII renderer using NumPy and pygame-ce,
with a scrolling source-code panel at the bottom for Reels/TikTok/Shorts.

Controls:
    Space : Pause / Resume
    R     : Restart animation
    F     : Trigger extra stardust burst
    S     : Save PNG screenshot
    Esc   : Quit

Export high-quality 1080x1920 MP4 for Reels (requires ffmpeg in PATH):
    python santa_sleigh.py --export santa_sleigh_reels.mp4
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
LOOP_DURATION = 18.0
FPS = 30

# Timeline (seconds)
T_SKY = (-1.5, 0.3)                     # Moon & snowy hills appear
T_FLIGHT_IN = -1.2                      # Sleigh & reindeer enter from the left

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
    MAT_MOON,
    MAT_HILLS,
    MAT_SLEIGH_RED,
    MAT_GOLD,
    MAT_SANTA_WHITE,
    MAT_SACK,
    MAT_DEER_BROWN,
    MAT_ANTLER,
    MAT_RUDOLPH_NOSE,
    MAT_REINS,
    MAT_STARDUST,
    MAT_SNOW,
    MAT_BG_STAR,
    MAT_PINE,
    MAT_TRUNK,
    MAT_BUSH,
) = range(16)

PALETTE = np.array(
    [
        [235, 232, 195],  # MAT_MOON
        [68, 108, 152],   # MAT_HILLS (icy night blue)
        [235, 36, 58],    # MAT_SLEIGH_RED
        [255, 206, 84],   # MAT_GOLD
        [248, 248, 255],  # MAT_SANTA_WHITE
        [168, 106, 62],   # MAT_SACK
        [176, 114, 68],   # MAT_DEER_BROWN
        [218, 178, 128],  # MAT_ANTLER
        [255, 45, 70],    # MAT_RUDOLPH_NOSE
        [255, 224, 130],  # MAT_REINS
        [255, 215, 100],  # MAT_STARDUST
        [220, 238, 255],  # MAT_SNOW
        [185, 215, 255],  # MAT_BG_STAR
        [42, 172, 82],    # MAT_PINE
        [118, 72, 40],    # MAT_TRUNK
        [54, 138, 74],    # MAT_BUSH
    ],
    dtype=np.float32,
) / 255.0

WHITE = np.array([1.0, 1.0, 1.0], dtype=np.float32)

FOCAL = 2.65
CENTER_Y = 0.47
SLEIGH_SCALE = 1.25


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def progress(t, start, end):
    return smoothstep((t - start) / max(end - start, 1e-5))


# ==============================================================================
# 3D Geometry Builders (Moon, Hills, Sleigh, Reindeer)
# ==============================================================================
def build_moon(cx=-0.50, cy=1.02, cz=1.15, radius=0.34):
    """Creates a 3D crescent moon by carving an offset sphere from a disc/sphere."""
    u = np.linspace(-radius, radius, 70)
    v = np.linspace(-radius, radius, 70)
    U, V = np.meshgrid(u, v)
    r2 = U**2 + V**2
    # Crescent mask: inside main circle, outside shifted circle
    in_main = r2 <= radius**2
    cut_mask = ((U + 0.14) ** 2 + (V - 0.06) ** 2) > (radius * 0.88) ** 2
    mask = in_main & cut_mask
    x = U[mask] + cx
    y = V[mask] + cy
    z = cz - 0.06 * np.sqrt(np.maximum(0.0, radius**2 - r2[mask]))
    p = np.stack([x, y, z], axis=-1).astype(np.float32)
    n = np.stack([U[mask] / radius, V[mask] / radius, np.full(len(x), -0.6)], axis=-1).astype(np.float32)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
    return p, n, np.full(len(p), MAT_MOON, dtype=np.int32), np.full(len(p), 10, dtype=np.int32)


def build_snowy_hills():
    """Creates distant snowy rolling hills along the bottom of the night sky."""
    x = np.linspace(-1.75, 1.75, 85)
    z = np.linspace(-0.2, 1.4, 24)
    X, Z = np.meshgrid(x, z)
    Y = -0.82 + 0.09 * np.sin(X * 2.1 + 0.5) + 0.05 * np.cos(Z * 3.0 + X)
    p = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    n = np.tile([0.0, 0.9, -0.35], (len(p), 1)).astype(np.float32)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return p, n, np.full(len(p), MAT_HILLS, dtype=np.int32), np.full(len(p), 15, dtype=np.int32)


def build_forest_and_vegetation():
    """Creates 3D pine trees and low snowy bushes along the bottom hills."""
    pts, norms, mats, parts = [], [], [], []
    rng = np.random.default_rng(2026)

    rows_spec = [  # (z, scale range, spacing, jitter)
        (1.15, (0.55, 0.80), 0.24, 0.07),
        (0.80, (0.75, 1.05), 0.26, 0.08),
        (0.40, (1.05, 1.50), 0.52, 0.14),
    ]
    tree_specs = []
    for tz, (s0, s1), step, jit in rows_spec:
        for tx in np.arange(-1.55, 1.56, step):
            tree_specs.append((float(tx + rng.uniform(-jit, jit)), tz + float(rng.uniform(-0.08, 0.08)), float(rng.uniform(s0, s1))))
    pid_counter = 60
    for tx, tz, sc in tree_specs:
        ty0 = -0.82 + 0.09 * np.sin(tx * 2.1 + 0.5) + 0.05 * np.cos(tz * 3.0 + tx)
        # Trunk
        th = np.linspace(0, 2 * np.pi, 10, endpoint=False)
        vy = np.linspace(ty0 - 0.03, ty0 + 0.10 * sc, 5)
        T, V = np.meshgrid(th, vy)
        p_tr = np.stack([0.024 * sc * np.cos(T) + tx, V, 0.024 * sc * np.sin(T) + tz], axis=-1).reshape(-1, 3)
        n_tr = np.stack([np.cos(T), np.zeros_like(T), np.sin(T)], axis=-1).reshape(-1, 3)
        pts.append(p_tr); norms.append(n_tr)
        mats.append(np.full(len(p_tr), MAT_TRUNK, dtype=np.int32))
        parts.append(np.full(len(p_tr), pid_counter, dtype=np.int32))
        pid_counter += 1

        # 3 layered pine cones
        fat = float(rng.uniform(0.85, 1.2))
        tiers = [
            (0.06 * sc, 0.22 * sc, 0.19 * sc * fat, 0.04 * sc),
            (0.15 * sc, 0.33 * sc, 0.15 * sc * fat, 0.03 * sc),
            (0.25 * sc, 0.43 * sc, 0.11 * sc * fat, 0.02 * sc),
            (0.34 * sc, 0.54 * sc, 0.07 * sc * fat, 0.0),
        ]
        for yb, yt, rb, rt in tiers:
            th = np.linspace(0, 2 * np.pi, 22, endpoint=False)
            vv = np.linspace(0, 1, 7)
            T, V = np.meshgrid(th, vv)
            scallop = 1.0 + 0.10 * np.sin(6 * T) * (1.0 - V)
            r = (rb + (rt - rb) * V) * scallop
            y = ty0 + yb + (yt - yb) * V
            p_cn = np.stack([r * np.cos(T) + tx, y, r * np.sin(T) + tz], axis=-1).reshape(-1, 3)
            n_cn = np.stack([np.cos(T), np.full_like(T, 0.45), np.sin(T)], axis=-1).reshape(-1, 3)
            n_cn /= np.linalg.norm(n_cn, axis=1, keepdims=True) + 1e-6
            pts.append(p_cn); norms.append(n_cn)
            mats.append(np.full(len(p_cn), MAT_PINE, dtype=np.int32))
            parts.append(np.full(len(p_cn), pid_counter, dtype=np.int32))
            pid_counter += 1

    # Low bushes / vegetation tufts along the hills
    for _ in range(22):
        bx = float(rng.uniform(-1.48, 1.48))
        bz = float(rng.uniform(0.10, 1.15))
        bs = float(rng.uniform(0.05, 0.095))
        by0 = -0.82 + 0.09 * np.sin(bx * 2.1 + 0.5) + 0.05 * np.cos(bz * 3.0 + bx)
        th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        ph = np.linspace(0.0, np.pi / 2, 5)
        T, P = np.meshgrid(th, ph)
        p_bs = np.stack([
            bx + bs * 1.25 * np.cos(P) * np.cos(T),
            by0 + bs * 0.85 * np.sin(P),
            bz + bs * np.cos(P) * np.sin(T),
        ], axis=-1).reshape(-1, 3)
        n_bs = np.stack([np.cos(P) * np.cos(T), np.sin(P), np.cos(P) * np.sin(T)], axis=-1).reshape(-1, 3)
        pts.append(p_bs); norms.append(n_bs)
        mats.append(np.full(len(p_bs), MAT_BUSH, dtype=np.int32))
        parts.append(np.full(len(p_bs), pid_counter, dtype=np.int32))
        pid_counter += 1

    return (
        np.vstack(pts).astype(np.float32),
        np.vstack(norms).astype(np.float32),
        np.concatenate(mats),
        np.concatenate(parts),
    )


def build_sleigh():
    """Creates a 3D sleigh facing +X, with runners, red body, toy sack, and Santa."""
    pts, norms, mats, parts = [], [], [], []

    # 1. Twin curved golden runners (left & right in Z)
    t_r = np.linspace(-0.34, 0.36, 36)
    for side in (-0.11, 0.11):
        rx = t_r
        # Upward curl at the front (+X)
        ry = -0.14 + np.where(t_r > 0.16, 1.8 * (t_r - 0.16) ** 2, 0.0)
        rz = np.full_like(t_r, side)
        p_run = np.stack([rx, ry, rz], axis=-1)
        # Struts connecting runner to sleigh bed
        for sx in (-0.20, 0.10):
            sy = np.linspace(-0.14, -0.05, 5)
            p_st = np.stack([np.full_like(sy, sx), sy, np.full_like(sy, side)], axis=-1)
            p_run = np.vstack([p_run, p_st])
        pts.append(p_run)
        norms.append(np.tile([0.0, 0.3, -1.0], (len(p_run), 1)))
        mats.append(np.full(len(p_run), MAT_GOLD, dtype=np.int32))
        parts.append(np.full(len(p_run), 20, dtype=np.int32))

    # 2. Sleigh body (curved trough)
    u = np.linspace(-0.28, 0.24, 24)
    v = np.linspace(0.0, 1.0, 10)
    U, V = np.meshgrid(u, v)
    # High back (-X), low middle, curved front (+X)
    top_y = 0.12 - 0.12 * smoothstep((U + 0.25) / 0.28) + 0.07 * smoothstep((U - 0.08) / 0.16)
    y_b = -0.05 + (top_y + 0.05) * V
    for side in (-0.11, 0.11):
        p_w = np.stack([U.ravel(), y_b.ravel(), np.full(U.size, side)], axis=-1)
        pts.append(p_w)
        norms.append(np.tile([0.0, 0.2, np.sign(side)], (len(p_w), 1)))
        w_mat = np.where(V.ravel() > 0.85, MAT_GOLD, MAT_SLEIGH_RED).astype(np.int32)
        mats.append(w_mat)
        parts.append(np.full(len(p_w), 21, dtype=np.int32))

    # Floor & back panel
    z_f = np.linspace(-0.11, 0.11, 8)
    U2, Z2 = np.meshgrid(u, z_f)
    p_fl = np.stack([U2.ravel(), np.full(U2.size, -0.05), Z2.ravel()], axis=-1)
    pts.append(p_fl); norms.append(np.tile([0.0, 1.0, 0.0], (len(p_fl), 1)))
    mats.append(np.full(len(p_fl), MAT_SLEIGH_RED, dtype=np.int32))
    parts.append(np.full(len(p_fl), 22, dtype=np.int32))

    # 3. Toy sack in the back
    th = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    ph = np.linspace(-np.pi / 2, np.pi / 2, 9)
    T, P = np.meshgrid(th, ph)
    sx = -0.15 + 0.095 * np.cos(P) * np.cos(T)
    sy = 0.07 + 0.11 * np.sin(P)
    sz = 0.085 * np.cos(P) * np.sin(T)
    p_sk = np.stack([sx, sy, sz], axis=-1).reshape(-1, 3)
    n_sk = np.stack([np.cos(P) * np.cos(T), np.sin(P), np.cos(P) * np.sin(T)], axis=-1).reshape(-1, 3)
    pts.append(p_sk); norms.append(n_sk)
    mats.append(np.full(len(p_sk), MAT_SACK, dtype=np.int32))
    parts.append(np.full(len(p_sk), 23, dtype=np.int32))

    # 4. Santa (torso + beard + hat)
    # Torso
    T, P = np.meshgrid(np.linspace(0, 2 * np.pi, 14, endpoint=False), np.linspace(-0.6, 1.0, 8))
    p_sa = np.stack([0.02 + 0.07 * np.cos(P) * np.cos(T), 0.09 + 0.09 * np.sin(P), 0.07 * np.cos(P) * np.sin(T)], axis=-1).reshape(-1, 3)
    pts.append(p_sa); norms.append(np.tile([0.2, 0.4, -0.8], (len(p_sa), 1)))
    mats.append(np.full(len(p_sa), MAT_SLEIGH_RED, dtype=np.int32))
    parts.append(np.full(len(p_sa), 24, dtype=np.int32))

    # Head/Beard + Hat
    T, P = np.meshgrid(np.linspace(0, 2 * np.pi, 12, endpoint=False), np.linspace(-1.0, 1.0, 6))
    p_hd = np.stack([0.03 + 0.048 * np.cos(P) * np.cos(T), 0.21 + 0.048 * np.sin(P), 0.048 * np.cos(P) * np.sin(T)], axis=-1).reshape(-1, 3)
    pts.append(p_hd); norms.append(np.tile([0.2, 0.3, -0.8], (len(p_hd), 1)))
    mats.append(np.full(len(p_hd), MAT_SANTA_WHITE, dtype=np.int32))
    parts.append(np.full(len(p_hd), 25, dtype=np.int32))

    # Hat cone
    for k in np.linspace(0, 1, 6):
        r_h = 0.048 * (1.0 - k)
        ang = np.linspace(0, 2 * np.pi, 10, endpoint=False)
        p_ht = np.stack([0.03 - 0.05 * k + r_h * np.cos(ang), 0.25 + 0.09 * k + np.zeros_like(ang), r_h * np.sin(ang)], axis=-1)
        pts.append(p_ht); norms.append(np.tile([0.0, 0.5, -0.8], (len(p_ht), 1)))
        mats.append(np.full(len(p_ht), MAT_SLEIGH_RED if k < 0.85 else MAT_SANTA_WHITE, dtype=np.int32))
        parts.append(np.full(len(p_ht), 26, dtype=np.int32))

    return (
        np.vstack(pts).astype(np.float32),
        np.vstack(norms).astype(np.float32),
        np.concatenate(mats),
        np.concatenate(parts),
    )


def build_reindeer_frame(t, phase_offset=0.0, is_rudolph=False, part_base=30):
    """Creates a 3D galloping reindeer facing +X at local origin."""
    pts, norms, mats, parts = [], [], [], []
    gallop = np.sin(t * 7.5 + phase_offset)

    # Body (ellipsoid)
    th = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    x_b = np.linspace(-0.12, 0.12, 12)
    T, X = np.meshgrid(th, x_b)
    r_b = 0.052 * np.sqrt(np.maximum(0.05, 1.0 - (X / 0.13) ** 2))
    p_b = np.stack([X, r_b * np.sin(T) + 0.02 * gallop, r_b * np.cos(T)], axis=-1).reshape(-1, 3)
    n_b = np.stack([np.zeros_like(X), np.sin(T), np.cos(T)], axis=-1).reshape(-1, 3)
    pts.append(p_b); norms.append(n_b)
    mats.append(np.full(len(p_b), MAT_DEER_BROWN, dtype=np.int32))
    parts.append(np.full(len(p_b), part_base, dtype=np.int32))

    # Neck & Head
    s_n = np.linspace(0, 1, 7)
    for k in s_n:
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        rn = 0.030 * (1.0 - 0.25 * k)
        cx = 0.10 + 0.07 * k
        cy = 0.03 + 0.10 * k + 0.02 * gallop
        p_nk = np.stack([cx + rn * np.cos(ang), cy + np.zeros_like(ang), rn * np.sin(ang)], axis=-1)
        pts.append(p_nk); norms.append(np.tile([0.4, 0.3, -0.8], (len(p_nk), 1)))
        mats.append(np.full(len(p_nk), MAT_DEER_BROWN, dtype=np.int32))
        parts.append(np.full(len(p_nk), part_base + 1, dtype=np.int32))

    # Snout
    snout_x = np.linspace(0.17, 0.24, 5)
    for sx in snout_x:
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        p_sn = np.stack([np.full_like(ang, sx), 0.13 + 0.022 * np.sin(ang) + 0.02 * gallop, 0.022 * np.cos(ang)], axis=-1)
        pts.append(p_sn); norms.append(np.tile([0.7, 0.3, -0.5], (len(p_sn), 1)))
        mats.append(np.full(len(p_sn), MAT_DEER_BROWN, dtype=np.int32))
        parts.append(np.full(len(p_sn), part_base + 2, dtype=np.int32))

    # Rudolph's glowing red nose
    nose_pos = np.array([[0.25, 0.13 + 0.02 * gallop, 0.0]], dtype=np.float32)
    if is_rudolph:
        pts.append(nose_pos); norms.append(np.array([[1.0, 0.0, -0.5]], dtype=np.float32))
        mats.append(np.array([MAT_RUDOLPH_NOSE], dtype=np.int32))
        parts.append(np.array([part_base + 3], dtype=np.int32))

    # Antlers
    for side in (-0.022, 0.022):
        for s_a in np.linspace(0, 1, 6):
            ax = 0.15 - 0.04 * s_a
            ay = 0.16 + 0.10 * s_a + 0.02 * gallop
            az = side * (1.0 + 1.4 * s_a)
            p_ant = np.array([[ax, ay, az], [ax + 0.025 * s_a, ay + 0.02, az]], dtype=np.float32)
            pts.append(p_ant); norms.append(np.tile([0.0, 0.5, -0.8], (2, 1)))
            mats.append(np.full(2, MAT_ANTLER, dtype=np.int32))
            parts.append(np.full(2, part_base + 4, dtype=np.int32))

    # 4 Animated Galloping Legs
    leg_specs = [
        # (hip_x, side_z, swing_phase)
        (0.08, -0.032, 0.0),
        (0.08, 0.032, 0.4),
        (-0.08, -0.032, np.pi),
        (-0.08, 0.032, np.pi + 0.4),
    ]
    for hx, hz, lph in leg_specs:
        ang = 0.55 * np.sin(t * 7.5 + phase_offset + lph)
        for d_l in np.linspace(0.0, 0.12, 6):
            lx = hx + d_l * np.sin(ang)
            ly = -0.01 - d_l * np.cos(ang) + 0.02 * gallop
            p_lg = np.array([[lx, ly, hz]], dtype=np.float32)
            pts.append(p_lg); norms.append(np.array([[0.0, 0.0, -1.0]], dtype=np.float32))
            mats.append(np.array([MAT_DEER_BROWN], dtype=np.int32))
            parts.append(np.array([part_base + 5], dtype=np.int32))

    return (
        np.vstack(pts).astype(np.float32),
        np.vstack(norms).astype(np.float32),
        np.concatenate(mats),
        np.concatenate(parts),
        nose_pos[0],
    )


# ==============================================================================
# Flight Path & Stardust Particle System
# ==============================================================================
def flight_pose(t):
    """Returns world position (x, y, z) and heading yaw/pitch of the sleigh."""
    # Flies smoothly from left (-1.5) to right (+1.5) across the loop,
    # curving toward the camera in the middle and rising toward the moon
    u = np.clip((t - T_FLIGHT_IN) / (LOOP_DURATION - T_FLIGHT_IN - 0.6), 0.0, 1.0)
    x = -1.55 + u * 3.15
    y = -0.26 + 0.20 * np.sin(u * np.pi * 1.35) + 0.16 * (u**1.6)
    z = 0.55 - 0.45 * np.sin(u * np.pi)
    # Approximate tangent for heading
    du = 0.01
    u2 = min(1.0, u + du)
    x2 = -1.55 + u2 * 3.15
    y2 = -0.26 + 0.20 * np.sin(u2 * np.pi * 1.35) + 0.16 * (u2**1.6)
    z2 = 0.55 - 0.45 * np.sin(u2 * np.pi)
    dx, dy, dz = x2 - x, y2 - y, z2 - z
    yaw = -np.arctan2(dz, max(dx, 1e-4))
    pitch = np.arctan2(dy, max(np.hypot(dx, dz), 1e-4))
    return np.array([x, y, z], dtype=np.float32), float(yaw), float(pitch), u


def transform_local_to_world(p, pos, yaw, pitch, scale=1.0):
    p = p * scale
    # Pitch around Z, then yaw around Y
    cp, sp = np.cos(pitch), np.sin(pitch)
    x1 = p[:, 0] * cp - p[:, 1] * sp
    y1 = p[:, 0] * sp + p[:, 1] * cp
    z1 = p[:, 2]

    cy, sy = np.cos(yaw), np.sin(yaw)
    xw = x1 * cy + z1 * sy + pos[0]
    yw = y1 + pos[1]
    zw = -x1 * sy + z1 * cy + pos[2]
    return np.stack([xw, yw, zw], axis=-1)


class StardustSystem:
    def __init__(self, count=140, seed=13):
        rng = np.random.default_rng(seed)
        self.count = count
        self.age_offset = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.spread = rng.normal(0.0, 0.055, (count, 3)).astype(np.float32)
        self.drift_y = rng.uniform(-0.14, 0.04, count).astype(np.float32)
        self.size = rng.uniform(0.35, 1.0, count).astype(np.float32)

    def sample(self, t, boost_t=-99.0):
        pts, alphas, sizes = [], [], []
        extra = 1.45 if (0.0 <= t - boost_t <= 2.2) else 1.0
        for i in range(self.count):
            age = (t * 0.65 + self.age_offset[i]) % 1.0
            emit_t = t - age * 1.4
            if emit_t < T_FLIGHT_IN:
                continue
            pos, yaw, pitch, u = flight_pose(emit_t)
            if u <= 0.01 or u >= 0.99:
                continue
            # Emit from behind the sleigh runners
            back = transform_local_to_world(np.array([[-0.32, -0.06, 0.0]], dtype=np.float32), pos, yaw, pitch)[0]
            p = back + self.spread[i] * (0.4 + age * 2.2) * extra
            p[1] += self.drift_y[i] * age
            pts.append(p)
            alphas.append((1.0 - age) ** 1.4)
            sizes.append(self.size[i])
        if not pts:
            return np.zeros((0, 3), dtype=np.float32), np.zeros(0), np.zeros(0)
        return np.array(pts, dtype=np.float32), np.array(alphas, dtype=np.float32), np.array(sizes, dtype=np.float32)


class BgStars:
    def __init__(self, count=75, seed=101):
        rng = np.random.default_rng(seed)
        self.x = rng.uniform(0.02, 0.98, count)
        self.y = rng.uniform(0.03, 0.80, count)
        self.phase = rng.uniform(0, 2 * np.pi, count)
        self.freq = rng.uniform(1.5, 3.8, count)


# ==============================================================================
# Scene & Camera
# ==============================================================================
def camera_transform(p):
    # Subtle fixed downward tilt so hills sit nicely at the bottom
    cp, sp = np.cos(0.10), np.sin(0.10)
    y = p[:, 1] * cp - p[:, 2] * sp
    z = p[:, 1] * sp + p[:, 2] * cp + 2.85
    return p[:, 0], y, z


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


class SleighScene:
    def __init__(self):
        self.moon = build_moon()
        self.hills = build_snowy_hills()
        self.forest = build_forest_and_vegetation()
        self.sleigh = build_sleigh()
        self.stardust = StardustSystem()
        self.bg_stars = BgStars()
        rng = np.random.default_rng(55)
        self.snow_x = rng.uniform(0.02, 0.98, 55)
        self.snow_y = rng.uniform(0.0, 1.0, 55)
        self.snow_spd = rng.uniform(0.06, 0.14, 55)

    def _sky_light(self, t, body, cols, rows):
        """Cell background colours: night gradient, moon halo and a soft aurora."""
        u = (np.arange(cols)[None, :] + 0.5) / cols
        v = (np.arange(rows)[:, None] + 0.5) / rows
        w = 2 * np.pi * t / LOOP_DURATION  # integer harmonics keep the loop seamless
        bg = np.array([0.006, 0.010, 0.036]) * (1 - v)[..., None] + np.array([0.020, 0.040, 0.082]) * v[..., None]

        # aurora ribbon drifting slowly across the upper sky
        yc = 0.30 + 0.07 * np.sin(u * 5.0 + w) + 0.03 * np.sin(u * 11.0 - 2 * w)
        ribbon = np.exp(-((v - yc) / 0.065) ** 2)
        curtain = 0.55 + 0.45 * np.sin(u * 17.0 + 3 * w) * np.sin(u * 6.0 - w)
        aur = ribbon * curtain * np.clip(0.4 + u * 0.9, 0.0, 1.0)
        tint = np.array([0.020, 0.150, 0.095]) * (1 - 0.5 * ((v - yc) > 0)[..., None]) + np.array([0.040, 0.030, 0.085]) * ((v - yc) > 0)[..., None]
        bg = bg + 1.2 * aur[..., None] * tint

        # moon halo
        mx, my, mz = camera_transform(np.asarray([[-0.50, 1.02, 1.15]], dtype=np.float32))
        aspect = 1.0
        cx = 0.5 + mx[0] / mz[0] * FOCAL * 0.5 / (cols * self._cw / max(rows * self._ch, 1))
        cy = CENTER_Y - my[0] / mz[0] * FOCAL * 0.5
        d2 = ((u - cx) * (cols * self._cw / max(rows * self._ch, 1))) ** 2 + (v - cy) ** 2
        bg = bg + (np.exp(-d2 / 0.0065) * 0.05 + np.exp(-d2 / 0.035) * 0.08)[..., None] * np.array([0.80, 0.86, 1.0])

        # cold glow where the hills meet the sky; solid cells get a faint tinted base
        bg = bg + (np.exp(-((v - 0.80) / 0.10) ** 2) * 0.035)[..., None] * np.array([0.5, 0.8, 1.0])
        return np.clip(bg, 0.0, 1.0)

    def render_frame(self, t, cols, rows, cw, ch, boost_t=-99.0):
        self._cw, self._ch = cw, ch
        char = np.zeros((rows, cols), dtype=np.int32)
        col = np.zeros((rows, cols, 3), dtype=np.float32)
        steady = np.zeros((rows, cols), dtype=bool)
        aspect = (cols * cw) / max(rows * ch, 1)

        # 1. Twinkling background stars & gentle night snow
        for sx_n, sy_n, ph, fr in zip(self.bg_stars.x, self.bg_stars.y, self.bg_stars.phase, self.bg_stars.freq):
            b = 0.22 + 0.78 * max(0.0, np.sin(t * fr + ph)) ** 2
            ix, iy = int(sx_n * cols), int(sy_n * rows)
            if 0 <= iy < rows and 0 <= ix < cols:
                char[iy, ix] = ord("*" if b > 0.78 else ("+" if b > 0.45 else ".")) - CHAR_OFFSET
                col[iy, ix] = PALETTE[MAT_BG_STAR] * b

        for sx_n, sy0, spd in zip(self.snow_x, self.snow_y, self.snow_spd):
            sy_n = (sy0 + t * spd) % 0.88
            ix = int((sx_n + 0.012 * np.sin(t * 1.5 + sy0 * 10)) * cols)
            iy = int(sy_n * rows)
            if 0 <= iy < rows and 0 <= ix < cols and char[iy, ix] == 0:
                char[iy, ix] = ord(".") - CHAR_OFFSET
                col[iy, ix] = PALETTE[MAT_SNOW] * 0.45

        # 2. Solid 3D geometry
        pts_l, nrm_l, mat_l, prt_l = [], [], [], []
        g_sky = progress(t, *T_SKY)
        if g_sky > 0.01:
            mp, mn, mm, mpid = self.moon
            pts_l.append(mp); nrm_l.append(mn); mat_l.append(mm); prt_l.append(mpid)
            hp, hn, hm, hpid = self.hills
            pts_l.append(hp); nrm_l.append(hn); mat_l.append(hm); prt_l.append(hpid)
            fp, fn, fm, fpid = self.forest
            pts_l.append(fp); nrm_l.append(fn); mat_l.append(fm); prt_l.append(fpid)

        rudolph_world = None
        if t >= T_FLIGHT_IN:
            pos, yaw, pitch, u = flight_pose(t)
            if 0.0 < u < 1.0:
                # Sleigh
                sp, sn, sm, spid = self.sleigh
                pts_l.append(transform_local_to_world(sp, pos, yaw, pitch, SLEIGH_SCALE))
                nrm_l.append(transform_local_to_world(sn, np.zeros(3), yaw, pitch))
                mat_l.append(sm); prt_l.append(spid)

                # 2 Reindeer in front (+X)
                deer_offsets = [
                    (np.array([0.62, 0.04, 0.0]), 0.0, False, 30),
                    (np.array([1.14, 0.09, 0.0]), 1.6, True, 40),
                ]
                for idx_d, (d_off, ph_d, is_rud, pbase) in enumerate(deer_offsets):
                    dp, dn, dm, dpid, nose_loc = build_reindeer_frame(t, ph_d, is_rud, pbase)
                    dp_local = dp + d_off
                    pts_l.append(transform_local_to_world(dp_local, pos, yaw, pitch, SLEIGH_SCALE))
                    nrm_l.append(transform_local_to_world(dn, np.zeros(3), yaw, pitch))
                    mat_l.append(dm); prt_l.append(dpid)
                    if is_rud:
                        rudolph_world = transform_local_to_world((nose_loc + d_off)[None, :], pos, yaw, pitch, SLEIGH_SCALE)[0]

                # Glowing golden reins connecting sleigh to reindeer
                rein_x = np.linspace(0.20, 1.24, 26)
                rein_y = 0.08 + 0.05 * np.sin((rein_x - 0.20) * 3.0)
                for rz in (-0.04, 0.04):
                    rp = np.stack([rein_x, rein_y, np.full_like(rein_x, rz)], axis=-1).astype(np.float32)
                    pts_l.append(transform_local_to_world(rp, pos, yaw, pitch, SLEIGH_SCALE))
                    nrm_l.append(np.tile([0.0, 0.3, -1.0], (len(rp), 1)))
                    mats_r = np.full(len(rp), MAT_REINS, dtype=np.int32)
                    mat_l.append(mats_r); prt_l.append(np.full(len(rp), 50, dtype=np.int32))

        depth = np.full((rows, cols), 99.0, dtype=np.float32)
        body = np.zeros((rows, cols), dtype=bool)

        if pts_l:
            P = np.vstack(pts_l)
            N = np.vstack(nrm_l)
            M = np.concatenate(mat_l)
            K = np.concatenate(prt_l)

            x, y, z = camera_transform(P)
            zz = np.maximum(z, 0.2)
            sx = (0.5 + x / zz * FOCAL * 0.5 / aspect) * cols
            sy = (CENTER_Y - y / zz * FOCAL * 0.5) * rows
            ix, iy = sx.astype(np.int32), sy.astype(np.int32)
            ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (z > 0.2)

            order = np.argsort(-z[ok])
            idx = np.flatnonzero(ok)[order]
            ix, iy = ix[idx], iy[idx]

            light_dir = np.array([0.4, 0.7, -0.6], dtype=np.float32)
            light_dir /= np.linalg.norm(light_dir)
            lum = np.clip(0.35 + 0.65 * np.maximum(0.0, N[idx] @ light_dir), 0.18, 1.0)
            lum = np.where((M[idx] == MAT_MOON) | (M[idx] == MAT_RUDOLPH_NOSE), 1.0, lum)

            rgb = PALETTE[M[idx]]
            part = np.full((rows, cols), -1, dtype=np.int32)
            lum_grid = np.zeros((rows, cols), dtype=np.float32)
            rgb_grid = np.zeros((rows, cols, 3), dtype=np.float32)

            part[iy, ix] = K[idx]
            depth[iy, ix] = z[idx]
            lum_grid[iy, ix] = lum
            rgb_grid[iy, ix] = rgb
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

            sky_fade = g_sky if t < T_SKY[1] else 1.0
            c_body = np.where(edge, outline_char(gx, gy), fill_c)
            bright = np.where(edge, np.maximum(0.85, lum_grid), 0.48 + 0.62 * lum_grid)
            # Hills dimmed slightly so sleigh pops
            is_hill = part == 15
            bright = np.where(is_hill, bright * 0.52 * sky_fade, bright)
            is_moon = part == 10
            is_forest = part >= 60
            far = np.clip(1.30 - 0.30 * (depth - 2.6), 0.40, 1.0)
            bright = np.where(is_forest, bright * sky_fade * far, bright)
            bright = np.where(is_moon, np.maximum(bright, 0.9) * 0.95 * sky_fade, bright)

            char = np.where(body, c_body, char)
            col = np.where(body[..., None], rgb_grid * bright[..., None], col)
            steady |= body

        # 3. Golden stardust wake behind the sleigh
        sd_p, sd_a, sd_s = self.stardust.sample(t, boost_t)
        if len(sd_p):
            sx_w, sy_w, sz_w = camera_transform(sd_p)
            qx = ((0.5 + sx_w / np.maximum(sz_w, 0.2) * FOCAL * 0.5 / aspect) * cols).astype(np.int32)
            qy = ((CENTER_Y - sy_w / np.maximum(sz_w, 0.2) * FOCAL * 0.5) * rows).astype(np.int32)
            m = (qx >= 0) & (qx < cols) & (qy >= 0) & (qy < rows) & (sz_w > 0.2)
            qx, qy, sz_w, sa, ss = qx[m], qy[m], sz_w[m], sd_a[m], sd_s[m]
            front = ~body[qy, qx] | (sz_w < depth[qy, qx] - 0.03)
            qx, qy, sa, ss = qx[front], qy[front], sa[front], ss[front]
            char[qy, qx] = np.where(ss * sa > 0.55, ord("*") - CHAR_OFFSET, np.where(sa > 0.30, ord("+") - CHAR_OFFSET, ord(".") - CHAR_OFFSET))
            col[qy, qx] = PALETTE[MAT_STARDUST] * (sa[:, None] * 1.15)

        # 4. Rudolph's glowing nose flare
        if rudolph_world is not None:
            rx, ry, rz = camera_transform(rudolph_world[None, :])
            rcx = int((0.5 + rx[0] / max(rz[0], 0.2) * FOCAL * 0.5 / aspect) * cols)
            rcy = int((CENTER_Y - ry[0] / max(rz[0], 0.2) * FOCAL * 0.5) * rows)
            pulse = 0.8 + 0.35 * np.sin(t * 6.0)
            draw_star_flare(char, col, rcy, rcx, reach=3, rgb=PALETTE[MAT_RUDOLPH_NOSE], strength=pulse)

        bg = self._sky_light(t, body, cols, rows)
        return char, np.clip(col, 0.0, 1.35), steady, bg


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

        try:
            raw_lines = Path(__file__).read_text(encoding="utf-8").splitlines()
        except OSError:
            raw_lines = ["def flight_pose(t):", "    return x, y, z"]

        start_idx = 0
        for i, ln in enumerate(raw_lines):
            if ln.startswith("def build_sleigh"):
                start_idx = i
                break
        self.lines = [ln[:86] for ln in raw_lines[start_idx:] if ln.strip()][: round(2.0 * LOOP_DURATION)]
        if not self.lines:
            self.lines = ["def santa_sleigh(): pass"]

        self.line_surfs = [self._render_line(ln) for ln in self.lines]
        self.total_h = len(self.line_surfs) * self.line_h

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
        if text.lstrip().startswith("#"):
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

        pygame.draw.line(panel, (36, 52, 74), (24, 0), (self.width - 24, 0), 1)
        header_h = self.line_h + 10
        dot_y = header_h // 2
        pygame.draw.circle(panel, (180, 75, 75), (34, dot_y), 4)
        pygame.draw.circle(panel, (195, 160, 75), (48, dot_y), 4)
        pygame.draw.circle(panel, (75, 165, 105), (62, dot_y), 4)
        title = self.header_font.render("santa_sleigh.py", True, (115, 135, 160))
        panel.blit(title, (78, (header_h - title.get_height()) // 2))

        status = self.header_font.render(f"running · {FPS} fps", True, (115, 135, 160))
        panel.blit(status, (self.width - 24 - status.get_width(), (header_h - status.get_height()) // 2))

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
        # Longer golden trail fade for stardust wake
        fade = pygame.Surface((self.width, self.height))
        fade.fill((0, 0, 0))
        fade.set_alpha(120)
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
            out.blit(pygame.transform.smoothscale(small, (self.width, self.height)), (0, 0), special_flags=pygame.BLEND_ADD)
        return out


# ==============================================================================
# Main Loop & High-Quality Reels MP4 Export
# ==============================================================================
def build_composite(width, height, font_px_sky, font_px_code):
    sky_h = int(height * 0.70)
    code_h = height - sky_h
    renderer = AsciiRenderer(width, sky_h, font_px=font_px_sky)
    scroller = CodeScroller(width, code_h, font_px=font_px_code)
    scene = SleighScene()
    return renderer, scroller, scene


def export_video(output_path, width=1080, height=1920):
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("Erro: 'ffmpeg' nao encontrado no PATH. Instale o ffmpeg ou grave a janela.")
        sys.exit(1)

    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    renderer, scroller, scene = build_composite(width, height, font_px_sky=18, font_px_code=17)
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
        sky_surf = renderer.render(*frame)
        frame_buf.blit(sky_surf, (0, 0))
        scroller.draw(frame_buf, t)
        proc.stdin.write(pygame.image.tostring(frame_buf, "RGB"))
        if (f + 1) % 30 == 0 or f + 1 == total_frames:
            print(f"  {f + 1}/{total_frames} frames")

    proc.stdin.close()
    proc.wait()
    pygame.quit()
    print(f"Video salvo em: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Treno 3D em ASCII (Reels 9:16)")
    parser.add_argument("--export", metavar="ARQUIVO.mp4", help="Exporta MP4 vertical 1080x1920 em alta qualidade")
    args = parser.parse_args()

    if args.export:
        export_video(args.export)
        return

    pygame.init()
    width, height = 540, 960
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Treno 3D em ASCII (9:16) — Space: Pausar | F: Poeira Estelar | S: Print | Esc: Sair")
    clock = pygame.time.Clock()

    renderer, scroller, scene = build_composite(width, height, font_px_sky=10, font_px_code=10)

    t = 0.0
    paused = False
    boost_t = -99.0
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
                    boost_t = -99.0
                    renderer.trail.fill((0, 0, 0))
                elif event.key == pygame.K_f:
                    boost_t = t
                elif event.key == pygame.K_s:
                    fname = f"santa_sleigh_reels_{int(time.time())}.png"
                    pygame.image.save(screen, fname)
                    print(f"Screenshot salva: {fname}")

        if not paused:
            t = (t + dt) % LOOP_DURATION

        frame = scene.render_frame(t, renderer.cols, renderer.rows, renderer.cw, renderer.ch, boost_t)
        sky_surf = renderer.render(*frame)
        screen.blit(sky_surf, (0, 0))
        scroller.draw(screen, t)
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()