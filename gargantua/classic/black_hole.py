"""
Gargantua — Interstellar / Eternals-Style Black Hole Birth in Micro-ASCII — Reels 9:16
Cinematic 4-stage birth animation (spinning singularity -> implosion into black sphere ->
wide horizontal accretion disk & gravitational lensing arches) in vectorized Micro-ASCII.

Controls:
    Space : Pause / Resume
    R     : Restart animation
    S     : Save PNG screenshot
    Esc   : Quit

Export high-quality 1080x1920 MP4 for Reels (requires ffmpeg in PATH):
    python black_hole.py --export gargantua_reels.mp4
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
# Configuration
# ==============================================================================
LOOP_DURATION = 18.0
FPS = 30

# Cinematic Birth Timeline (seconds)
T_SINGULARITY = (0.1, 1.8)              # Tiny spinning point grows & swirls
T_COLLAPSE = (1.8, 3.0)                 # Implodes into pitch-black Event Horizon + Photon Ring
T_DISK_GROW = (2.8, 5.2)                # Wide horizontal accretion disk & halos shoot out

RAMPS = [
    " .,:;",
    ":;-=+*",
    "*#%@8",
    "#%@8$",
]
CHAR_OFFSET = 32
FILL_TABLE = np.array(
    [[ord(r[i % len(r)]) - CHAR_OFFSET for i in range(10)] for r in RAMPS],
    dtype=np.int32,
)

# Interstellar palette: cream-white core -> peach-gold -> fiery amber -> deep crimson
COL_WHITE_HOT = np.array([1.00, 0.97, 0.92], dtype=np.float32)
COL_PEACH = np.array([1.00, 0.80, 0.56], dtype=np.float32)
COL_AMBER = np.array([0.96, 0.45, 0.14], dtype=np.float32)
COL_CRIMSON = np.array([0.48, 0.12, 0.04], dtype=np.float32)
COL_STAR = np.array([0.78, 0.88, 1.00], dtype=np.float32)

R_HORIZON_FINAL = 0.20                  # Final black hole shadow radius


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def progress(t, start, end):
    return smoothstep((t - start) / max(end - start, 1e-5))


def interstellar_color(intensity):
    h = np.clip(intensity, 0.0, 1.35)
    t1 = np.clip(h / 0.35, 0.0, 1.0)[..., None]
    t2 = np.clip((h - 0.35) / 0.40, 0.0, 1.0)[..., None]
    t3 = np.clip((h - 0.75) / 0.45, 0.0, 1.0)[..., None]

    c = COL_CRIMSON * t1
    c = np.where(h[..., None] >= 0.35, COL_AMBER * (1.0 - t2) + COL_PEACH * t2, c)
    c = np.where(h[..., None] >= 0.75, COL_PEACH * (1.0 - t3) + COL_WHITE_HOT * t3, c)
    return c * np.clip(h[..., None] * 1.25, 0.0, 1.35)


# ==============================================================================
# Gargantua Scene (Birth Animation + Wide Horizontal Disk)
# ==============================================================================
class GargantuaScene:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        n_stars = 150
        self.sx = rng.uniform(-1.15, 1.15, n_stars).astype(np.float32)
        self.sy = rng.uniform(-1.05, 1.05, n_stars).astype(np.float32)
        self.s_phase = rng.uniform(0, 2 * np.pi, n_stars).astype(np.float32)
        self.s_freq = rng.uniform(1.2, 3.0, n_stars).astype(np.float32)

    def render_frame(self, t, cols, rows, cw, ch):
        char = np.zeros((rows, cols), dtype=np.int32)
        col = np.zeros((rows, cols, 3), dtype=np.float32)
        steady = np.zeros((rows, cols), dtype=bool)
        aspect = (cols * cw) / max(rows * ch, 1)

        roll = -0.38 + 0.015 * np.sin(t * 0.25)
        cr, sr = np.cos(roll), np.sin(roll)

        # Zoomed-in coordinates (0.74x span = ~1.35x larger black hole & disk)
        rr, cc = np.mgrid[0:rows, 0:cols]
        sx_n = ((cc / max(cols - 1, 1)) - 0.5) * 1.48 * aspect
        sy_n = (0.50 - (rr / max(rows - 1, 1))) * 1.48

        nx = sx_n * cr + sy_n * sr
        ny = -sx_n * sr + sy_n * cr
        r_2d = np.hypot(nx, ny)
        ang = np.arctan2(ny, nx)

        # 1. Background starfield (subtly pulled/warped as singularity collapses)
        g_col = progress(t, *T_COLLAPSE)
        r_st = np.hypot(self.sx, self.sy)
        deflect = 1.0 + (0.040 / np.maximum(r_st**2, 0.02)) * g_col
        wx, wy = self.sx * deflect, self.sy * deflect
        rx_s = wx * cr - wy * sr
        ry_s = wx * sr + wy * cr
        ix_s = ((0.5 + rx_s * 0.5 / aspect) * cols).astype(np.int32)
        iy_s = ((0.50 - ry_s * 0.5) * rows).astype(np.int32)
        ok_s = (ix_s >= 0) & (ix_s < cols) & (iy_s >= 0) & (iy_s < rows) & (r_st > R_HORIZON_FINAL * g_col * 1.05)
        b_st = 0.25 + 0.75 * np.maximum(0.0, np.sin(t * self.s_freq + self.s_phase)) ** 2
        ix_s, iy_s, b_st = ix_s[ok_s], iy_s[ok_s], b_st[ok_s]
        char[iy_s, ix_s] = np.where(b_st > 0.75, ord("*") - CHAR_OFFSET, np.where(b_st > 0.42, ord("+") - CHAR_OFFSET, ord(".") - CHAR_OFFSET))
        col[iy_s, ix_s] = COL_STAR * b_st[:, None]

        total_heat = np.zeros((rows, cols), dtype=np.float32)

        # 2. Stage 1: Spinning Singularity Vortex (t = 0.1 .. 2.6s)
        if t < T_COLLAPSE[1] + 0.2:
            g_sing = progress(t, *T_SINGULARITY)
            fade_sing = 1.0 - progress(t, T_COLLAPSE[0] + 0.3, T_COLLAPSE[1])
            if fade_sing > 0.01:
                sing_r = 0.03 + 0.16 * g_sing
                spiral = 0.65 + 0.35 * np.sin(ang * 3.0 - r_2d * 26.0 + t * 9.0)
                sing_heat = np.exp(-(r_2d**2) / (2.0 * (sing_r * 0.55) ** 2)) * spiral * 1.35 * fade_sing
                total_heat = np.maximum(total_heat, sing_heat)

        # 3. Stage 2 & 3: Black Hole Shadow + Wide Horizontal Accretion Disk + Circular Halos
        if t >= T_COLLAPSE[0]:
            # Event Horizon expands from 0.02 -> R_HORIZON_FINAL
            r_h = R_HORIZON_FINAL * (0.10 + 0.90 * g_col)
            g_disk = progress(t, *T_DISK_GROW)

            # A. WIDE, BRIGHT HORIZONTAL ACCRETION DISK (dominates left & right!)
            y_squash = 0.22
            r_disk = np.hypot(nx, ny / y_squash)
            th_disk = np.arctan2(ny / y_squash, nx)

            # Disk shoots outward from r_h to 1.18 during T_DISK_GROW
            max_disk_r = r_h * 1.1 + 1.06 * g_disk
            rad_mask = smoothstep((max_disk_r - r_disk) / 0.16) * smoothstep((r_disk - r_h * 0.96) / 0.06)
            rad_fall = np.exp(-((np.maximum(0.0, r_disk - r_h * 1.05)) ** 1.30) / 0.56)

            # Slow, heavy Keplerian plasma bands
            spin_d = th_disk - t * (0.50 / np.maximum(r_disk, 0.30))
            rings_d = (
                0.72
                + 0.18 * np.sin(r_disk * 34.0 - t * 0.75)
                + 0.10 * np.sin(spin_d * 3.0 + r_disk * 14.0)
            )
            # Fuller 3D disk thickness wrapping cleanly around the shadow
            disk_thick = 0.115 * (0.42 + 0.58 * np.exp(-np.abs(nx) * 0.95))
            vert_env = np.exp(-(ny**2) / (disk_thick**2))

            doppler_d = 1.0 + 0.28 * (-nx / np.maximum(r_disk, 0.25))
            disk_heat = rings_d * rad_mask * rad_fall * vert_env * doppler_d * 1.42 * g_disk

            # Front half of disk crosses cleanly IN FRONT of the black hole shadow
            front_disk = (ny <= 0.042) & (ny >= -0.09) & (r_disk >= r_h * 0.98)

            # B. TIGHT CIRCULAR LENSED HALOS (hugging the black sphere, not overpowering the disk)
            arch_r = r_h * 1.08 + np.where(ny >= 0, 0.075, 0.055)
            arch_w = np.where(ny >= 0, 0.068, 0.052)
            # Smoothly flare into the horizontal disk near ny ~ 0
            flare = 0.075 * np.exp(-(ny**2) / 0.018)
            r_eff = r_2d - flare * (np.abs(nx) / np.maximum(r_2d, 0.2))
            arch_env = np.exp(-((r_eff - arch_r) ** 2) / (2.0 * (arch_w * 0.60) ** 2))
            arch_env *= smoothstep((r_2d - r_h * 1.03) / 0.02)

            spin_a = ang + t * 0.42
            rings_a = 0.72 + 0.18 * np.sin((r_eff - r_h) * 55.0 - t * 0.6) + 0.10 * np.cos(spin_a * 4.0)
            doppler_a = 1.0 + 0.26 * (-nx / np.maximum(r_2d, 0.25))
            arch_heat = rings_a * arch_env * doppler_a * np.where(ny >= 0, 1.08, 0.88) * g_disk

            # C. RAZOR-SHARP PHOTON RING
            photon_ring = np.exp(-((r_2d - r_h * 1.02) ** 2) / 0.00016) * 1.30 * g_col

            # Carve out pure black Event Horizon shadow (except where front disk crosses!)
            in_shadow = r_2d < r_h
            arch_heat = np.where(in_shadow, 0.0, arch_heat)
            disk_heat = np.where(in_shadow & (~front_disk), 0.0, disk_heat)
            photon_ring = np.where(front_disk & (disk_heat > 0.45), 0.0, photon_ring)

            bh_heat = np.maximum(np.maximum(disk_heat, arch_heat), photon_ring)
            bh_heat = np.where(in_shadow & (~front_disk), 0.0, bh_heat)
            total_heat = np.maximum(total_heat, bh_heat)

        # 4. Map to Micro-ASCII & Interstellar colors
        hit = total_heat > 0.07
        h_hash = (rr * 7919 + cc * 104729) % 9973
        lvl = np.clip((total_heat * 3.2).astype(np.int32), 0, 3)
        ch_plasma = FILL_TABLE[lvl, (h_hash + int(t * 2.2)) % 10]

        rgb_plasma = interstellar_color(total_heat)
        char = np.where(hit, ch_plasma, char)
        col = np.where(hit[..., None], rgb_plasma, col)
        steady |= hit

        return char, np.clip(col, 0.0, 1.35), steady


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
            raw_lines = ["def interstellar_color(intensity):", "    return rgb"]

        start_idx = 0
        for i, ln in enumerate(raw_lines):
            if ln.startswith("def interstellar_color"):
                start_idx = i
                break
        self.lines = [ln[:86] for ln in raw_lines[start_idx : start_idx + 140] if ln.strip()]
        if not self.lines:
            self.lines = ["def gargantua(): pass"]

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
        title = self.header_font.render("black_hole.py", True, (115, 135, 160))
        panel.blit(title, (78, (header_h - title.get_height()) // 2))

        view_y = header_h + 6
        panel.set_clip(pygame.Rect(0, view_y, self.width, self.height - view_y))
        scroll_px = (t * (self.line_h * 2.2)) % self.total_h
        y_cursor = view_y - (self.total_h - scroll_px) % self.total_h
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
# Vectorized Micro-ASCII & Intense Double-Bloom Renderer
# ==============================================================================
class AsciiRenderer:
    def __init__(self, width=1080, height=1180, font_px=11):
        self.width = width
        self.height = height
        self.font = pygame.font.SysFont("consolas,dejavusansmono,monospace", font_px)
        self.cw, self.ch = self.font.size("M")
        self.cols = width // self.cw
        self.rows = height // self.ch
        self.grid_w = self.cols * self.cw
        self.grid_h = self.rows * self.ch

        self.glyph_masks = np.zeros((95, self.ch, self.cw), dtype=np.float32)
        for code in range(32, 127):
            surf = self.font.render(chr(code), True, (255, 255, 255)).convert_alpha()
            arr = pygame.surfarray.array_alpha(surf)
            gw, gh = min(arr.shape[0], self.cw), min(arr.shape[1], self.ch)
            self.glyph_masks[code - 32, :gh, :gw] = arr[:gw, :gh].T / 255.0

        self.canvas = pygame.Surface((width, height))
        self.trail_buf = np.zeros((self.grid_h, self.grid_w, 3), dtype=np.float32)

    def render(self, char, col, steady):
        safe_char = np.clip(char, 0, 94)
        rgb255 = np.clip(col * 255.0, 0.0, 255.0).astype(np.float32)
        masks = self.glyph_masks[safe_char]
        grid_rgb = (
            (masks[..., None] * rgb255[:, :, None, None, :])
            .transpose(0, 2, 1, 3, 4)
            .reshape(self.grid_h, self.grid_w, 3)
        )

        moving_rgb = rgb255 * (~steady)[:, :, None]
        mov_grid = (
            (masks[..., None] * moving_rgb[:, :, None, None, :])
            .transpose(0, 2, 1, 3, 4)
            .reshape(self.grid_h, self.grid_w, 3)
        )
        self.trail_buf = np.maximum(self.trail_buf * 0.55, mov_grid)
        final_rgb = np.maximum(grid_rgb, self.trail_buf).astype(np.uint8)

        self.canvas.fill((0, 0, 0))
        sub = self.canvas.subsurface((0, 0, self.grid_w, self.grid_h))
        pygame.surfarray.blit_array(sub, final_rgb.transpose(1, 0, 2))
        out = self.canvas.copy()

        glow1 = pygame.transform.smoothscale(out, (self.width // 4, self.height // 4))
        glow1 = pygame.transform.smoothscale(glow1, (self.width, self.height))
        glow2 = pygame.transform.smoothscale(out, (self.width // 8, self.height // 8))
        glow2 = pygame.transform.smoothscale(glow2, (self.width, self.height))

        glow1.set_alpha(150)
        glow2.set_alpha(115)
        out.blit(glow1, (0, 0), special_flags=pygame.BLEND_ADD)
        out.blit(glow2, (0, 0), special_flags=pygame.BLEND_ADD)
        return out


# ==============================================================================
# Main Loop & High-Quality Reels MP4 Export
# ==============================================================================
def build_composite(width, height, font_px_space, font_px_code):
    space_h = int(height * 0.62)
    code_h = height - space_h
    renderer = AsciiRenderer(width, space_h, font_px=font_px_space)
    scroller = CodeScroller(width, code_h, font_px=font_px_code)
    scene = GargantuaScene()
    return renderer, scroller, scene


def export_video(output_path, width=1080, height=1920):
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("Erro: 'ffmpeg' nao encontrado no PATH. Instale o ffmpeg ou grave a janela.")
        sys.exit(1)

    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    renderer, scroller, scene = build_composite(width, height, font_px_space=11, font_px_code=17)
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
    print(f"Renderizando {total_frames} frames em {width}x{height} (Gargantua Micro-ASCII HD) para {output_path}...")
    for f in range(total_frames):
        t = f / FPS
        char, col, steady = scene.render_frame(t, renderer.cols, renderer.rows, renderer.cw, renderer.ch)
        space_surf = renderer.render(char, col, steady)
        frame_buf.blit(space_surf, (0, 0))
        scroller.draw(frame_buf, t)
        proc.stdin.write(pygame.image.tostring(frame_buf, "RGB"))
        if (f + 1) % 30 == 0 or f + 1 == total_frames:
            print(f"  {f + 1}/{total_frames} frames")

    proc.stdin.close()
    proc.wait()
    pygame.quit()
    print(f"Video salvo em: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Gargantua 3D em Micro-ASCII (Reels 9:16)")
    parser.add_argument("--export", metavar="ARQUIVO.mp4", help="Exporta MP4 vertical 1080x1920 em alta qualidade")
    args = parser.parse_args()

    if args.export:
        export_video(args.export)
        return

    pygame.init()
    width, height = 540, 960
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Gargantua Micro-ASCII (9:16) — Space: Pausar | R: Reiniciar | S: Print | Esc: Sair")
    clock = pygame.time.Clock()

    renderer, scroller, scene = build_composite(width, height, font_px_space=7, font_px_code=10)

    t = 0.0
    paused = False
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
                    renderer.trail_buf.fill(0.0)
                elif event.key == pygame.K_s:
                    fname = f"gargantua_reels_{int(time.time())}.png"
                    pygame.image.save(screen, fname)
                    print(f"Screenshot salva: {fname}")

        if not paused:
            t = (t + dt) % LOOP_DURATION

        char, col, steady = scene.render_frame(t, renderer.cols, renderer.rows, renderer.cw, renderer.ch)
        space_surf = renderer.render(char, col, steady)
        screen.blit(space_surf, (0, 0))
        scroller.draw(screen, t)
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()