"""
Motor de arte ASCII animada (NumPy + pygame-ce).

Uma cena é um objeto com o método frame(t, grid) que devolve (char, fg, bg):
    char : int32  (rows, cols)     use code("#") ou glyphs(".:*#")[nivel]
    fg   : float32 (rows, cols, 3) cor do caractere, 0..1
    bg   : float32 (rows, cols, 3) cor de fundo da célula, 0..1

Linha de comando (vale para qualquer cena que chame run):
    python cena.py                      janela 540x960 (Espaço, R, S, Esc)
    python cena.py --shot 0,6,12        salva PNGs sem abrir janela
    python cena.py --export video.mp4   MP4 (precisa de ffmpeg)
    Opções: --size 1080x1920  --font 11  --no-code
"""

import argparse
import inspect
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pygame

__all__ = ["np", "code", "glyphs", "rgb", "smoothstep", "progress", "mix", "noise", "fbm",
           "loop_noise", "reflect", "Grid", "run"]


# ------------------------------------------------------------------------------
# Helpers de cena
# ------------------------------------------------------------------------------
def code(c):
    return ord(c) - 32


def glyphs(ramp):
    return np.array([code(c) for c in ramp], dtype=np.int32)


def rgb(r, g, b):
    return np.array([r, g, b], dtype=np.float32)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def progress(t, start, end):
    return smoothstep((t - start) / max(end - start, 1e-5))


def mix(a, b, k):
    """Interpola cores: a e b são cores (3,) ou imagens; k é um campo (rows, cols)."""
    return a + (b - a) * np.asarray(k, dtype=np.float32)[..., None]


_LATTICE = np.random.default_rng(7).random((256, 256)).astype(np.float32)


def noise(x, y):
    """Value noise suave em 0..1."""
    x, y = np.broadcast_arrays(x, y)
    xi, yi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = smoothstep(x - xi), smoothstep(y - yi)
    x0, y0, x1, y1 = xi & 255, yi & 255, (xi + 1) & 255, (yi + 1) & 255
    top = _LATTICE[y0, x0] * (1 - fx) + _LATTICE[y0, x1] * fx
    bot = _LATTICE[y1, x0] * (1 - fx) + _LATTICE[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def fbm(x, y):
    return 0.57 * noise(x, y) + 0.29 * noise(x * 2.1, y * 2.1) + 0.14 * noise(x * 4.3, y * 4.3)


def loop_noise(x, y, t, period, radius=1.5):
    """Ruído animado que fecha o loop: em t = period volta ao valor de t = 0."""
    a = 2.0 * np.pi * (t % period) / period
    return noise(x + radius * np.cos(a), y + radius * np.sin(a))


class Grid:
    """Dimensões e coordenadas da grade. U e V vão de 0 a 1 (V = 0 no topo)."""

    def __init__(self, cols, rows, cw, ch):
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.aspect = (cols * cw) / (rows * ch)       # use (U - x) * aspect em círculos
        u = (np.arange(cols, dtype=np.float32) + 0.5) / cols
        v = (np.arange(rows, dtype=np.float32) + 0.5) / rows
        self.U, self.V = np.meshgrid(u, v)

    def canvas(self):
        shape = (self.rows, self.cols)
        return (np.zeros(shape, dtype=np.int32),
                np.zeros(shape + (3,), dtype=np.float32),
                np.zeros(shape + (3,), dtype=np.float32))


def reflect(t, grid, char, fg, bg, horizon, period=18.0, stretch=1.4,
            tint=(0.66, 0.80, 0.96), water=(0.004, 0.018, 0.052)):
    """Substitui tudo abaixo de horizon (0..1) por um espelho d'água do que está acima."""
    rows, cols = char.shape
    hr = int(horizon * rows)
    rr, cc = np.mgrid[hr:rows, 0:cols]
    d = (rr - hr).astype(np.float32)
    depth = d / max(rows - hr, 1)
    scale = 108.0 / rows
    w = 2.0 * np.pi * (t % period) / period          # frequências inteiras fecham o loop

    sway = (np.sin(d * scale * 1.15 - w * 7 + 5.0 * noise(cc * 0.05, d * 0.11))
            + 0.6 * np.sin(d * scale * 0.47 + w * 4 + cc * 0.07))
    sx = np.clip(cc + np.rint(sway * (0.25 + depth * 2.1)).astype(np.int32), 0, cols - 1)
    sy = np.clip(hr - 1 - (d * stretch).astype(np.int32), 0, max(hr - 1, 0))

    mirror = bg[sy, sx] + 0.42 * fg[sy, sx] * (char[sy, sx] != 0)[..., None]
    mirror = mirror * rgb(*tint) * (0.78 - 0.40 * depth)[..., None]
    ripple = loop_noise(cc * 0.16, d * scale * 0.85, t, period, radius=3.5)

    ink = np.where(ripple > 0.64, code("="),
                   np.where(ripple > 0.52, code("~"),
                            np.where(ripple > 0.40, code("-"), code(" "))))
    ink = np.where((ink == code(" ")) & (mirror.max(axis=-1) > 0.16), code(":"), ink)

    char[hr:] = ink
    bg[hr:] = mirror * (0.35 + 0.40 * ripple)[..., None] + rgb(*water)
    fg[hr:] = mirror * (0.80 + 1.10 * ripple)[..., None] + rgb(*water) * 4.0 * (ripple + 0.2)[..., None]


# ------------------------------------------------------------------------------
# Renderização
# ------------------------------------------------------------------------------
FONT_NAMES = "consolas,dejavusansmono,monospace"


class AsciiRenderer:
    def __init__(self, width, height, font_px, bold=False, bloom=((4, 70), (12, 45)), bloom_cut=60):
        self.width, self.height = width, height
        self.bloom, self.bloom_cut = bloom, bloom_cut
        font = pygame.font.SysFont(FONT_NAMES, font_px, bold=bold)
        cw, ch = font.size("M")
        self.grid = Grid(width // cw, height // ch, cw, ch)
        self.masks = np.zeros((95, ch, cw), dtype=np.float32)
        for n in range(32, 127):
            arr = pygame.surfarray.array_alpha(font.render(chr(n), True, (255, 255, 255)).convert_alpha())
            gw, gh = min(arr.shape[0], cw), min(arr.shape[1], ch)
            self.masks[n - 32, :gh, :gw] = arr[:gw, :gh].T / 255.0

    def render(self, char, fg, bg):
        g = self.grid
        masks = self.masks[np.clip(char, 0, 94)]
        fg255 = np.clip(fg * 255.0, 0.0, 255.0).astype(np.float32)
        bg255 = np.clip(bg * 255.0, 0.0, 255.0).astype(np.float32)
        img = ((bg255[:, :, None, None, :] + masks[..., None] * (fg255 - bg255)[:, :, None, None, :])
               .transpose(0, 2, 1, 3, 4)
               .reshape(g.rows * g.ch, g.cols * g.cw, 3)
               .astype(np.uint8))
        pad = ((0, self.height - img.shape[0]), (0, self.width - img.shape[1]), (0, 0))
        img = np.pad(img, pad, mode="edge")
        out = pygame.surfarray.make_surface(img.transpose(1, 0, 2)).convert()

        # Bloom: duas cópias borradas somadas por cima. O corte (subtração) faz
        # só as luzes brilharem, para um céu claro não lavar os caracteres.
        for divisor, alpha in self.bloom:
            small = pygame.transform.smoothscale(out, (self.width // divisor, self.height // divisor))
            small.fill((self.bloom_cut,) * 3, special_flags=pygame.BLEND_RGB_SUB)
            glow = pygame.transform.smoothscale(small, (self.width, self.height))
            glow.set_alpha(alpha)
            out.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)
        return out


class CodePanel:
    """Painel com o código da cena rolando (estilo Reels). Fecha o loop junto com o vídeo."""

    def __init__(self, width, height, font_px, path, period, speed=None, start=None):
        self.width, self.height, self.period = width, height, period
        self.title = path.name
        self.font = pygame.font.SysFont(FONT_NAMES, font_px)
        self.line_h = max(int(font_px * 1.45), 14)
        lines = [ln[:90] for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if start:
            first = next((i for i, ln in enumerate(lines) if ln.startswith(start)), 0)
            lines = lines[first:]
        # With a speed (lines/s), one loop scrolls exactly one block, so it closes seamlessly
        count = round(speed * period) if speed else 140
        self.lines = [self._line(ln) for ln in lines[:count]] or [self._line("# empty")]

    def _line(self, text):
        surf = pygame.Surface((self.width - 32, self.line_h), pygame.SRCALPHA)
        x = 0
        for tok in re.split(r"(#.*$|\".*?\"|'.*?'|\s+|[()\[\]{}.,:=+\-*/<>])", text):
            if not tok:
                continue
            if tok.startswith("#"):
                color = (92, 112, 138)
            elif tok[0] in "\"'":
                color = (210, 175, 105)
            elif tok in ("def", "class", "return", "for", "in", "if", "else", "import", "from"):
                color = (115, 195, 245)
            elif tok.isdigit():
                color = (155, 220, 145)
            else:
                color = (175, 190, 212)
            img = self.font.render(tok, True, color)
            surf.blit(img, (x, 0))
            x += img.get_width()
        return surf

    def draw(self, target, t):
        panel = pygame.Surface((self.width, self.height))
        panel.fill((4, 6, 12))
        panel.blit(self.font.render(self.title, True, (115, 135, 160)), (24, 8))
        top = self.line_h + 14
        panel.set_clip(pygame.Rect(0, top, self.width, self.height - top))
        total = len(self.lines) * self.line_h
        y = top - (t % self.period) / self.period * total
        while y < self.height:
            for surf in self.lines:
                if y + self.line_h > top and y < self.height:
                    panel.blit(surf, (24, int(y)))
                y += self.line_h
        target.blit(panel, (0, target.get_height() - self.height))


class _Composer:
    def __init__(self, scene, source, width, height, font_px, code_panel, period, opts):
        art_h = int(height * opts["art_ratio"]) if code_panel else height
        self.scene = scene
        self.overlay = opts["overlay"]
        self.renderer = AsciiRenderer(width, art_h, font_px, **opts["renderer"])
        self.panel = None
        if code_panel:
            self.panel = CodePanel(width, height - art_h, max(9, round(width / 64)), source, period,
                                   opts["code_speed"], opts["code_start"])

    def draw(self, target, t):
        char, fg, bg = self.scene.frame(t, self.renderer.grid)
        target.blit(self.renderer.render(char, fg, bg), (0, 0))
        if self.panel:
            self.panel.draw(target, t)
        if self.overlay:
            self.overlay(target, t, char, self.renderer.height)


def _export(comp, path, width, height, duration, fps):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("Erro: ffmpeg não encontrado no PATH.")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frame = pygame.Surface((width, height))
    total = int(duration * fps)
    for i in range(total):
        comp.draw(frame, i / fps)
        proc.stdin.write(pygame.image.tobytes(frame, "RGB"))
        if (i + 1) % fps == 0 or i + 1 == total:
            print(f"  {i + 1}/{total} frames", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("Erro: o ffmpeg falhou.")
    print(f"Vídeo salvo em: {path}")


def run(scene, duration=18.0, fps=30, title="ASCII art", art_ratio=0.62, overlay=None,
        code_speed=None, code_start=None, font=None, renderer=None):
    source = Path(inspect.stack()[1].filename)
    ap = argparse.ArgumentParser(description=title)
    ap.add_argument("--export", metavar="ARQUIVO.mp4")
    ap.add_argument("--shot", metavar="TEMPOS", help="ex.: 0,6,12")
    ap.add_argument("--size", help="LARGURAxALTURA (par), ex.: 1080x1920")
    ap.add_argument("--font", type=int, help="tamanho do caractere")
    ap.add_argument("--no-code", action="store_true", help="arte em tela cheia")
    args = ap.parse_args()

    headless = bool(args.export or args.shot)
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    default = "1080x1920" if headless else "540x960"
    width, height = (int(n) for n in (args.size or default).lower().split("x"))
    if width % 2 or height % 2:
        ap.error("largura e altura precisam ser pares")

    pygame.init()
    screen = pygame.display.set_mode((1, 1) if headless else (width, height))
    pygame.display.set_caption(title)
    font_px = args.font or (max(6, round(font * width / 1080)) if font else (11 if width >= 1000 else 7))
    opts = dict(art_ratio=art_ratio, overlay=overlay, code_speed=code_speed, code_start=code_start,
                renderer=renderer or {})
    comp = _Composer(scene, source, width, height, font_px, not args.no_code, duration, opts)

    if args.shot:
        frame = pygame.Surface((width, height))
        for t in (float(x) for x in args.shot.split(",")):
            comp.draw(frame, t)
            name = f"{source.stem}_{t:g}s.png"
            pygame.image.save(frame, name)
            print("salvo:", name)
    if args.export:
        _export(comp, args.export, width, height, duration, fps)
    if headless:
        pygame.quit()
        return

    clock, t, paused, last = pygame.time.Clock(), 0.0, False, time.perf_counter()
    while True:
        now = time.perf_counter()
        dt, last = min(now - last, 0.1), now
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    t = 0.0
                elif event.key == pygame.K_s:
                    pygame.image.save(screen, f"{source.stem}_{int(time.time())}.png")
        if not paused:
            t = (t + dt) % duration
        comp.draw(screen, t)
        pygame.display.flip()
        clock.tick(fps)
