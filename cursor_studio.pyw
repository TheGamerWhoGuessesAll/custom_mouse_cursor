import atexit
from concurrent.futures import ThreadPoolExecutor
import ctypes
import math
import os
import re
import subprocess
import sys
import threading
import time
import wave
import winsound
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageTk
import tkinter as tk
from tkinter import colorchooser, ttk

# Per-Monitor v2 DPI awareness + 1ms Windows multimedia timer resolution for tear-free 60 FPS preview
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
try:
    ctypes.windll.winmm.timeBeginPeriod(1)
except Exception:
    pass

from cursor_config import (
    BASE_DIR,
    DEFAULT_CONFIG,
    PRESETS,
    VALID_ADDONS,
    get_active_synergies,
    get_theme_synergy_hints,
    hex_to_rgb_tuple,
    is_standalone_shape_cfg,
    load_config,
    load_user_default,
    save_config,
    save_user_default,
)
from apply_cursor import apply_custom, apply_cursor_size
from addon_fx import ChronoweaveScheduler, draw_addon_behavior_fx
from generate_cursors import (
    _build_dismantle_ani_plan,
    _get_dpi_scale,
    _get_static_geo,
    build_chrono_anomaly_arrows,
    build_primary_pointers,
    build_secondary_cursors,
    get_pointer_hotspot,
    render_violent_prism_frame,
    save_transparent_gif,
)
from trail_effects import TRAIL_CATALOG, draw_trail
from ripple_effects import RIPPLE_CATALOG, draw_ripple

BG_ROOT = "#0d1117"

# (dropdown label, render mode) for GIF export
GIF_EXPORT_MODES = [
    ("Normal arrow", "arrow"),
    ("Typing (I-beam)", "ibeam"),
    ("Link hand", "hand"),
    ("Busy / working", "busy"),
    ("Help", "help"),
    ("Crosshair", "crosshair"),
    ("Pen / handwriting", "pen"),
    ("Not allowed", "no"),
    ("Up arrow", "uparrow"),
    ("Move (all directions)", "sizeall"),
    ("Resize vertical", "sizens"),
    ("Resize horizontal", "sizewe"),
    ("Resize diagonal (NW-SE)", "sizenwse"),
    ("Resize diagonal (NE-SW)", "sizenesw"),
]
BG_CARD = "#161b22"
BG_INPUT = "#21262d"
BG_TRACK = "#2a313c"
BORDER = "#30363d"
TEXT_MAIN = "#e6edf3"
TEXT_MUTED = "#8b949e"
ACCENT = "#38bdf8"
ACCENT_DARK = "#0c324a"
BTN_PRIMARY = "#2563eb"
OK_COLOR = "#3fb950"
WARN_COLOR = "#d29922"
ERR_COLOR = "#f85149"

BGM_WAV_PATH = os.path.join(BASE_DIR, "studio_bgm.wav")
STUDIO_PID_PATH = os.path.join(BASE_DIR, "studio.pid")
SHARPEN_PREVIEW = ImageFilter.UnsharpMask(radius=0.45, percent=110, threshold=1)

BORDER_LABELS = {
    "classic": "Classic Clean Rim",
    "prism_refract": "Holographic Prism Refraction",
    "flames": "Blazing Wildfire Flames",
    "dismantle": "Malevolent Dismantle (Borderless)",
    "slashes": "Samurai Corner Slashes",
    "lightning": "High-Voltage Tesla Bolts",
    "thorns": "Hooked Gothic Thorns",
    "crystals": "Faceted 3D Crystal Spires",
    "runes": "Imperial Gold Filigree",
    "plasma_beads": "Satin Blossom-Silk Rim",
    "sawtooth": "Forged Copper Gear & Sparks",
    "drip": "Radioactive Symbiote Drips",
    "double_rail": "Outrun Chrome Twin Rails",
    "prism_wave": "3D Braided Aurora Ribbons",
    "hypercube_4d": "4D Hypercube Projection",
    "experimental_mirror": "Raytraced 6-Bounce Optical Infinity-Mirror Cube",
    "experimental_mirror_v2": "Dark-Glass Raytraced HyperCube with Solid Mirrored Core",
    "experimental_mirror_v3": "True Infinity-Mirror 6-Bounce Receding Cube Lattice",
    "experimental_photo": "Static Cutout of Real HyperCube Infinity-Mirror Sculpture",
    "replica_mirror": "Calibrated 6-Bounce Optical Replica of Real HyperCube Sculpture",
    "event_horizon": "Relativistic Accretion & Event Horizon",
}


def make_border_icon_pil(style: str, c1_hex: str, c2_hex: str, size: int = 16) -> Image.Image:
    """Render a crisp 2x-supersampled custom icon for a theme's unique animated border effect."""
    s = size * 2  # 32x32 supersample canvas
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    r1, g1, b1 = hex_to_rgb_tuple(c1_hex or "#00ebff")
    r2, g2, b2 = hex_to_rgb_tuple(c2_hex or "#ffffff")
    c1 = (r1, g1, b1, 255)
    c2 = (r2, g2, b2, 255)
    cw = (255, 255, 255, 255)
    cd = (8, 12, 22, 235)

    if style == "flames":
        # Vivid roaring flame icon (outer flame + bright inner core)
        outer = [(16, 2), (24, 11), (26, 20), (22, 28), (16, 30), (10, 28), (6, 20), (9, 12), (13, 15)]
        inner = [(16, 11), (21, 18), (20, 25), (16, 27), (12, 25), (11, 18)]
        d.polygon(outer, fill=c1, outline=cd)
        d.polygon(inner, fill=c2)
        d.ellipse([13, 19, 19, 25], fill=cw)

    elif style == "dismantle":
        # Fierce JJK Malevolent Shrine criss-crossed X-slash (black ink + blood red + razor white core!)
        for a, b in (((4, 5), (28, 27)), ((28, 5), (4, 27))):
            d.line([a, b], fill=cd, width=7)
            d.line([a, b], fill=(255, 20, 58, 255), width=4)
            d.line([a, b], fill=cw, width=2)
        # Third fast horizontal slash accent
        d.line([(3, 16), (29, 14)], fill=(255, 20, 58, 220), width=2)

    elif style == "slashes":
        # Sleek curved samurai katana slash arc with forged steel highlight
        d.arc([3, 3, 29, 29], start=205, end=350, fill=cd, width=7)
        d.arc([3, 3, 29, 29], start=205, end=350, fill=c1, width=5)
        d.arc([5, 5, 27, 27], start=210, end=345, fill=c2, width=3)
        d.line([(6, 26), (26, 6)], fill=cw, width=2)

    elif style == "lightning":
        # Crisp high-voltage Tesla lightning bolt
        bolt = [(19, 2), (7, 17), (15, 17), (11, 30), (25, 14), (17, 14)]
        d.polygon(bolt, fill=c1, outline=cd)
        inner = [(18, 6), (11, 15), (17, 15), (14, 25), (21, 16), (16, 16)]
        d.polygon(inner, fill=cw)

    elif style == "thorns":
        # Wicked hooked gothic thorn-claw curving backward
        claw = [(6, 28), (11, 14), (21, 5), (28, 4), (21, 13), (18, 22), (24, 26), (12, 28)]
        d.polygon(claw, fill=c1, outline=cd)
        d.line([(9, 25), (15, 14), (25, 6)], fill=c2, width=3)
        d.line([(16, 13), (26, 5)], fill=cw, width=1)

    elif style == "crystals":
        # Faceted 3D gemstone crystal spire (left specular + right jewel face)
        left_f = [(16, 2), (7, 15), (11, 29), (16, 29)]
        right_f = [(16, 2), (25, 15), (21, 29), (16, 29)]
        d.polygon(left_f, fill=c1, outline=cd)
        d.polygon(right_f, fill=c2, outline=cd)
        d.line([(16, 3), (16, 28)], fill=cw, width=2)

    elif style == "runes":
        # Arcane spell-circle ring + glowing inner diamond rune
        d.ellipse([3, 3, 29, 29], outline=c1, width=3)
        diam = [(16, 7), (24, 16), (16, 25), (8, 16)]
        d.polygon(diam, fill=cd, outline=c2)
        d.polygon([(16, 10), (21, 16), (16, 22), (11, 16)], fill=c2)
        d.ellipse([14, 14, 18, 18], fill=cw)

    elif style == "plasma_beads":
        # Orbiting comet-pearl with glowing curving tail
        d.arc([4, 5, 28, 29], start=110, end=315, fill=c1, width=4)
        d.arc([6, 7, 26, 27], start=150, end=315, fill=c2, width=2)
        d.ellipse([17, 4, 29, 16], fill=cd)
        d.ellipse([18, 5, 28, 15], fill=c1)
        d.ellipse([20, 7, 26, 13], fill=cw)

    elif style == "sawtooth":
        # Spinning circular chainsaw gear with 8 raked teeth
        cx, cy = 16.0, 16.0
        pts = []
        for k in range(8):
            a0 = k * (2.0 * math.pi / 8.0)
            a1 = a0 + 0.28
            a2 = a0 + 0.56
            pts.append((cx + math.cos(a0) * 9.0, cy + math.sin(a0) * 9.0))
            pts.append((cx + math.cos(a1) * 14.5, cy + math.sin(a1) * 14.5))
            pts.append((cx + math.cos(a2) * 9.5, cy + math.sin(a2) * 9.5))
        d.polygon(pts, fill=c1, outline=cd)
        d.ellipse([10, 10, 22, 22], fill=cd, outline=c2, width=2)
        d.ellipse([13, 13, 19, 19], fill=cw)

    elif style == "drip":
        # Glossy falling liquid teardrop + mini trailing drop
        drop = [(16, 3), (24, 15), (25, 22), (21, 28), (16, 30), (11, 28), (7, 22), (8, 15)]
        d.polygon(drop, fill=c1, outline=cd)
        d.arc([10, 14, 21, 26], start=130, end=230, fill=c2, width=3)
        d.ellipse([11, 16, 15, 21], fill=cw)

    elif style == "double_rail":
        # Tron twin parallel neon rails with energy rungs
        d.line([(4, 24), (24, 4)], fill=cd, width=7)
        d.line([(4, 24), (24, 4)], fill=c1, width=4)
        d.line([(8, 28), (28, 8)], fill=cd, width=7)
        d.line([(8, 28), (28, 8)], fill=c2, width=4)
        for t in (0.28, 0.52, 0.76):
            ax, ay = 4 + 20 * t, 24 - 20 * t
            bx, by = 8 + 20 * t, 28 - 20 * t
            d.line([(ax, ay), (bx, by)], fill=cw, width=2)

    elif style == "celestial_cosmos":
        # Miniature tilted ringed Saturn-style planet icon for Celestial Nebula!
        d.arc([2, 10, 30, 22], start=180, end=360, fill=c2, width=3)
        d.ellipse([8, 8, 24, 24], fill=cd)
        d.ellipse([9, 9, 23, 23], fill=c1)
        d.ellipse([11, 11, 16, 16], fill=cw)
        d.arc([2, 10, 30, 22], start=0, end=180, fill=c2, width=3)

    elif style == "prism_wave":
        # Twin braided liquid-aurora sinusoidal ribbons crossing each other
        pts1 = [(x_i, 16 + math.sin(x_i * 0.28) * 8.5) for x_i in range(3, 30, 2)]
        pts2 = [(x_i, 16 - math.sin(x_i * 0.28) * 8.5) for x_i in range(3, 30, 2)]
        d.line(pts1, fill=cd, width=6)
        d.line(pts2, fill=cd, width=6)
        d.line(pts1, fill=c1, width=4)
        d.line(pts2, fill=c2, width=4)
        d.ellipse([13, 13, 19, 19], fill=cw)

    elif style in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "experimental_photo", "replica_mirror"):
        # 4D Tesseract miniature icon (nested Schlegel outer/inner squares + diagonal hyper-struts + glowing vertex)
        o_pts = [(5, 5), (27, 5), (27, 27), (5, 27)]
        i_pts = [(11, 11), (21, 11), (21, 21), (11, 21)]
        for a_p, b_p in zip(o_pts, i_pts):
            d.line([a_p, b_p], fill=cd, width=4)
            d.line([a_p, b_p], fill=c2, width=2)
        d.polygon(i_pts, outline=c2, width=2)
        for k in range(4):
            d.line([o_pts[k], o_pts[(k + 1) % 4]], fill=cd, width=4)
            d.line([o_pts[k], o_pts[(k + 1) % 4]], fill=c1, width=2)
        d.ellipse([2, 2, 8, 8], fill=cw)

    elif style == "event_horizon":
        # Miniature Gargantua Black Hole icon (tilted golden disc + pitch-black horizon + photon cusp)
        d.ellipse([6, 6, 26, 26], outline=c1, width=2)
        d.ellipse([9, 9, 23, 23], fill=(0, 0, 0, 255), outline=cw, width=2)
        d.line([(3, 21), (29, 11)], fill=c1, width=4)
        d.line([(3, 21), (29, 11)], fill=cw, width=2)
        d.ellipse([2, 2, 7, 7], fill=cw)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def stop_bgm():
    for flags in (winsound.SND_PURGE, 0):
        try:
            winsound.PlaySound(None, flags)
        except Exception:
            pass


def safe_alpha_composite(dst: Image.Image, src: Image.Image, x: int, y: int):
    dw, dh = dst.size
    sw, sh = src.size
    sx0 = max(0, -x)
    sy0 = max(0, -y)
    dx0 = max(0, x)
    dy0 = max(0, y)
    cw = min(sw - sx0, dw - dx0)
    ch = min(sh - sy0, dh - dy0)
    if cw <= 0 or ch <= 0:
        return
    if sx0 == 0 and sy0 == 0 and cw == sw and ch == sh:
        dst.alpha_composite(src, dest=(dx0, dy0))
    else:
        dst.alpha_composite(src.crop((sx0, sy0, sx0 + cw, sy0 + ch)), dest=(dx0, dy0))


def set_dark_titlebar(win: tk.Tk):
    try:
        win.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
        val = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
    except Exception:
        pass


def generate_bgm_wav(path: str, volume: float = 0.45):
    sr = 22050
    dur = 8.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    chords = [
        (110.0, 164.81, 220.0, 246.94, 329.63),
        (87.31, 174.61, 220.0, 261.63, 329.63),
        (130.81, 196.00, 246.94, 329.63, 392.00),
        (98.00, 196.00, 246.94, 293.66, 329.63),
    ]
    sig = np.zeros(n, dtype=np.float32)
    seg = n // 4
    for idx, freqs in enumerate(chords):
        i0 = idx * seg
        i1 = n if idx == 3 else (idx + 1) * seg
        lt = t[i0:i1]
        local_u = np.linspace(0.0, 1.0, i1 - i0, endpoint=False, dtype=np.float32)
        env = 0.35 + 0.65 * np.sin(local_u * math.pi) ** 0.7
        pad = np.zeros_like(lt)
        for f in freqs:
            pad += np.sin(2.0 * math.pi * f * lt)
            pad += 0.22 * np.sin(2.0 * math.pi * (f * 2.002) * lt)
        sig[i0:i1] = (pad / len(freqs)) * env

    shimmer = 0.08 * np.sin(2.0 * math.pi * 659.25 * t) * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.5 * t))
    out = np.clip((sig + shimmer) * 0.24 * max(0.05, min(1.0, volume)), -0.95, 0.95)
    pcm = (out * 32767.0).astype("<i2")

    tmp = f"{path}.{os.getpid()}.tmp"
    with wave.open(tmp, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    os.replace(tmp, path)


class CyberSlider(tk.Frame):
    """Sleek modern neon pill slider replacing ugly Windows 95 tk.Scale."""

    def __init__(
        self,
        parent,
        label: str,
        min_val: float,
        max_val: float,
        step: float,
        fmt_fn,
        on_change,
    ):
        super().__init__(parent, bg=BG_CARD)
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.step = float(step)
        self.fmt_fn = fmt_fn
        self.on_change = on_change
        self._value = self.min_val
        self._hover = False

        top = tk.Frame(self, bg=BG_CARD)
        top.pack(fill="x", pady=(0, 2))
        tk.Label(top, text=label, bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side="left")
        self.val_lbl = tk.Label(
            top,
            text="",
            bg="#101c33",
            fg=ACCENT,
            font=("Consolas", 9, "bold"),
            padx=7,
            pady=1,
        )
        self.val_lbl.pack(side="right")

        self.cv = tk.Canvas(
            self,
            height=26,
            bg=BG_CARD,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.cv.pack(fill="x")
        self.cv.bind("<Configure>", lambda _e: self._redraw())
        self.cv.bind("<Button-1>", self._on_pointer)
        self.cv.bind("<B1-Motion>", self._on_pointer)
        self.cv.bind("<Enter>", self._on_enter)
        self.cv.bind("<Leave>", self._on_leave)

    def get(self) -> float:
        return self._value

    def set(self, val: float, notify: bool = False):
        clamped = max(self.min_val, min(self.max_val, float(val)))
        steps = round((clamped - self.min_val) / self.step)
        snapped = round(self.min_val + steps * self.step, 4)
        snapped = max(self.min_val, min(self.max_val, snapped))
        changed = abs(snapped - self._value) > 1e-6
        self._value = snapped
        self.val_lbl.configure(text=self.fmt_fn(self._value))
        self._redraw()
        if notify and changed and self.on_change:
            self.on_change(self._value)

    def _on_enter(self, _e):
        self._hover = True
        self._redraw()

    def _on_leave(self, _e):
        self._hover = False
        self._redraw()

    def _on_pointer(self, event):
        w = max(40, self.cv.winfo_width())
        pad = 11.0
        u = (float(event.x) - pad) / max(1.0, w - 2.0 * pad)
        u = max(0.0, min(1.0, u))
        raw = self.min_val + u * (self.max_val - self.min_val)
        self.set(raw, notify=True)

    def _redraw(self):
        c = self.cv
        c.delete("all")
        w = max(60, c.winfo_width())
        h = max(24, c.winfo_height())
        cy = h // 2
        pad = 11.0
        u = (self._value - self.min_val) / max(1e-9, self.max_val - self.min_val)
        tx = pad + u * (w - 2.0 * pad)

        # Rounded background groove
        c.create_line(pad, cy, w - pad, cy, fill=BG_TRACK, width=6, capstyle="round")
        # Neon filled progress bar
        if tx > pad + 0.5:
            c.create_line(pad, cy, tx, cy, fill=ACCENT, width=6, capstyle="round")

        # Glowing circular thumb
        if self._hover:
            c.create_oval(tx - 10, cy - 10, tx + 10, cy + 10, fill="#09384a", outline="")
        c.create_oval(tx - 7, cy - 7, tx + 7, cy + 7, fill=ACCENT, outline="#07101f", width=1.5)
        c.create_oval(tx - 3.5, cy - 3.5, tx + 3.5, cy + 3.5, fill="#ffffff", outline="")


class SegmentedChoice(tk.Frame):
    """Clean clickable card/pill selector so options are visible at a glance without clunky dropdowns."""

    def __init__(self, parent, options: list[tuple[str, str]], columns: int, on_change, compact: bool = False):
        super().__init__(parent, bg=BG_CARD)
        self.options = options  # [(value, label), ...]
        self.on_change = on_change
        self._value = options[0][0]
        self._btns: dict[str, tk.Button] = {}

        for idx, (val, label) in enumerate(options):
            r, c = divmod(idx, columns)
            self.grid_columnconfigure(c, weight=1)
            b = tk.Button(
                self,
                text=label,
                command=lambda v=val: self.set(v, notify=True),
                bg=BG_INPUT,
                fg=TEXT_MUTED,
                activebackground="#1d2f52",
                activeforeground="#ffffff",
                relief="flat",
                bd=0,
                font=("Segoe UI", 8 if compact else 9, "bold"),
                pady=5 if compact else 8,
                padx=4 if compact else 8,
                cursor="hand2",
            )
            b.grid(row=r, column=c, sticky="ew", padx=2 if compact else 3, pady=2 if compact else 3)
            self._btns[val] = b

    def get(self) -> str:
        return self._value

    def set(self, val: str, notify: bool = False, allow_none: bool = False):
        if val not in self._btns and not allow_none:
            val = self.options[0][0]
        changed = val != self._value
        self._value = val
        for k, b in self._btns.items():
            active = k == val
            b.configure(
                bg=ACCENT_DARK if active else BG_INPUT,
                fg="#ffffff" if active else TEXT_MUTED,
                highlightthickness=1,
                highlightbackground=ACCENT if active else BORDER,
            )
        if notify and changed and self.on_change:
            self.on_change(val)


class CursorStudioApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Cyber-Prism Cursor Studio")
        ico_path = os.path.join(BASE_DIR, "studio_icon.ico")
        if os.path.exists(ico_path):
            try:
                self.iconbitmap(ico_path)
            except Exception:
                pass

        dpi_scale = max(1.0, self.winfo_fpixels("1i") / 96.0)
        w_init = int(1180 * min(dpi_scale, 1.18))
        h_init = int(750 * min(dpi_scale, 1.18))
        self.geometry(f"{w_init}x{h_init}")
        self.minsize(1060, 680)
        self.configure(bg=BG_ROOT)
        set_dark_titlebar(self)

        self.cfg = load_config()
        self._syncing = False
        self._closed = False
        self._bgm_playing = False
        self._live_save_after_id = None
        self._cursor_build_after_id = None
        self._bgm_regen_after_id = None
        self._anim_after_id = None
        self._last_focus_poll = 0.0

        self._build_lock = threading.Lock()
        self._building = False
        self._exporting_gif = False
        self._pending_cfg: dict | None = None
        self._apply_prog_after_id = None
        self._apply_prog_phase = 0  # 0=idle, 1=primary, 2=secondary
        self._apply_prog_val = 1.0
        self._apply_prog_start_t = 0.0
        self._apply_prog_p2_t = 0.0
        self._apply_prog_color = OK_COLOR
        self._est_timings = self._load_apply_timings()
        self._active_prog_mode = self._get_apply_mode_key(self.cfg)
        self._est_phase1_sec, self._est_phase2_sec = self._est_timings[self._active_prog_mode]

        # Real 64x64 cursor animation cache rendered by generate_cursors.py (pre-converted Tk sprites = 0.05ms/frame!)
        self._preview_frames: list[Image.Image] = []
        self._preview_tk_frames: list[ImageTk.PhotoImage] = []
        self._preview_seq: list[int] | None = None
        self._preview_hotspot: tuple[int, int] = (4, 4)
        self._preview_gen_token = 0
        self._ready_preview = None
        self._pending_tk_queue = None  # (token, frames, seq, built_tk_list)
        self._preview_step_pos = 0.0
        self._last_anim_t = time.perf_counter()
        self._chrono_sched = ChronoweaveScheduler(self._last_anim_t)
        self._chrono_history: list[list[float]] = []
        self._last_chrono_mode = "normal"
        self._chrono_preview_tk: dict[str, list[ImageTk.PhotoImage]] = {}
        self._ready_chrono_previews = None
        self._last_sprite_key = None
        self._bg_cache_size = (0, 0)
        self._bg_cache_img: Image.Image | None = None
        self._bg_tk_img: ImageTk.PhotoImage | None = None
        self._bg_item_id: int | None = None
        self._ov_item_id: int | None = None
        self._cur_item_id: int | None = None
        self._tk_ov_img: ImageTk.PhotoImage | None = None
        self._tk_preview_img: ImageTk.PhotoImage | None = None
        self._last_cur_idx = -1
        self._last_cur_pos = (-999, -999)

        self.trail_pts: list[tuple[float, float, float]] = []
        self.ripples: list[tuple[float, float, str, float]] = []
        self.mouse_x = 92.0
        self.mouse_y = 124.0

        self._init_ttk_style()
        self._build_ui()
        self._sync_ui_from_cfg()
        self._refresh_cursor_preview_cache()
        self._update_bgm_playback(regenerate=True)
        self._ensure_trail_running(force_restart=True)
        self._animate_preview()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<Unmap>", self._on_unmap)
        self.bind("<FocusOut>", lambda _e: self.after(120, self._check_bgm_focus))
        self.bind("<FocusIn>", lambda _e: self.after(60, self._check_bgm_focus))
        self.bind("<Map>", lambda _e: self.after(80, self._check_bgm_focus))
        self.deiconify()
        self.lift()
        self.attributes("-topmost", True)
        self.after(250, lambda: self.attributes("-topmost", False))
        self.focus_force()

    def _init_ttk_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Cyber.TNotebook",
            background=BG_CARD,
            borderwidth=0,
            tabmargins=[0, 0, 0, 6],
        )
        style.configure(
            "Cyber.TNotebook.Tab",
            background=BG_INPUT,
            foreground=TEXT_MUTED,
            padding=[12, 8],
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
        )
        style.map(
            "Cyber.TNotebook.Tab",
            background=[("selected", ACCENT_DARK), ("active", "#1c2d4d")],
            foreground=[("selected", "#ffffff"), ("active", TEXT_MAIN)],
        )

    def _build_ui(self):
        outer = tk.Frame(self, bg=BG_ROOT, padx=16, pady=14)
        outer.pack(fill="both", expand=True)
        outer.grid_columnconfigure(0, weight=0, minsize=385)
        outer.grid_columnconfigure(1, weight=1)
        outer.grid_rowconfigure(0, weight=1)

        # ---------------- LEFT PANEL: True 1:1 Preview + Status ----------------
        left = tk.Frame(outer, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        hdr = tk.Frame(left, bg=BG_CARD)
        hdr.pack(fill="x", pady=(0, 2))
        tk.Label(hdr, text="Cyber-Prism Studio", bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 15, "bold")).pack(side="left")
        self.btn_bgm_quick = tk.Button(
            hdr,
            text="Stop Music",
            command=self._toggle_bgm_quick,
            bg="#2d161b",
            fg="#fda4af",
            activebackground="#421c24",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_bgm_quick.pack(side="right")

        tk.Label(
            left,
            text="1:1 true pixel preview — move & left/right click below",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 10))

        self.canvas = tk.Canvas(
            left,
            width=355,
            height=290,
            bg="#0b101d",
            highlightthickness=1,
            highlightbackground=BORDER,
            bd=0,
            cursor="none",
        )
        self.canvas.pack(fill="x", pady=(0, 10))
        self.canvas.bind("<Motion>", self._on_canvas_move)
        self.canvas.bind("<Button-1>", lambda e: self._on_canvas_click(e, right=False))
        self.canvas.bind("<Button-3>", lambda e: self._on_canvas_click(e, right=True))

        self.synergy_box = tk.Frame(left, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, padx=10, pady=8)
        self.synergy_box.pack(fill="x", pady=(0, 10))
        self.sig_lbl = tk.Label(
            self.synergy_box,
            text="",
            bg=BG_ROOT,
            fg=TEXT_MAIN,
            font=("Segoe UI", 8, "bold"),
            wraplength=330,
            justify="left",
            anchor="w",
        )
        self.sig_lbl.pack(fill="x")
        self.syn_lbl = tk.Label(
            self.synergy_box,
            text="",
            bg=BG_ROOT,
            fg=TEXT_MUTED,
            font=("Segoe UI", 8),
            wraplength=330,
            justify="left",
            anchor="w",
        )
        self.syn_lbl.pack(fill="x", pady=(3, 0))

        self.status_lbl = tk.Label(
            left,
            text="Auto-Sync active — changes apply live.",
            bg=BG_ROOT,
            fg=OK_COLOR,
            font=("Segoe UI", 9, "bold"),
            wraplength=330,
            justify="left",
            padx=10,
            pady=7,
            anchor="w",
        )
        self.status_lbl.pack(fill="x", pady=(0, 4))

        self.apply_prog_canvas = tk.Canvas(
            left,
            height=5,
            bg=BG_TRACK,
            highlightthickness=0,
            bd=0,
        )
        self.apply_prog_canvas.pack(fill="x", pady=(0, 10))
        self.apply_prog_canvas.bind("<Configure>", lambda _e: self._draw_apply_progress())

        def_row = tk.Frame(left, bg=BG_CARD)
        def_row.pack(fill="x")
        def_row.grid_columnconfigure(0, weight=1)
        def_row.grid_columnconfigure(1, weight=1)

        self.btn_make_default = tk.Button(
            def_row,
            text="Save as Default",
            command=self._make_new_default,
            bg=ACCENT_DARK,
            fg="#a8f7ff",
            activebackground="#005b73",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=8,
            cursor="hand2",
        )
        self.btn_make_default.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_reset = tk.Button(
            def_row,
            text="Reset to Default",
            command=self._reset_defaults,
            bg=BG_INPUT,
            fg=TEXT_MAIN,
            activebackground="#1c2a47",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=8,
            cursor="hand2",
        )
        self.btn_reset.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        mode_row = tk.Frame(left, bg=BG_CARD)
        mode_row.pack(fill="x", pady=(6, 0))
        tk.Label(
            mode_row,
            text="GIF cursor type:",
            bg=BG_CARD,
            fg=TEXT_MAIN,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))
        self.export_mode_var = tk.StringVar(value=GIF_EXPORT_MODES[0][0])
        self.export_mode_combo = ttk.Combobox(
            mode_row,
            textvariable=self.export_mode_var,
            values=[label for label, _ in GIF_EXPORT_MODES],
            state="readonly",
            font=("Segoe UI", 9),
        )
        self.export_mode_combo.pack(side="left", fill="x", expand=True)

        gif_row = tk.Frame(left, bg=BG_CARD)
        gif_row.pack(fill="x", pady=(6, 0))
        gif_row.grid_columnconfigure(0, weight=1)
        gif_row.grid_columnconfigure(1, weight=1)

        self.btn_export_dark_gif = tk.Button(
            gif_row,
            text="Export Dark GIF",
            command=lambda: self._export_showcase_gif(transparent=False),
            bg=BG_INPUT,
            fg=TEXT_MAIN,
            activebackground="#2d333b",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=7,
            cursor="hand2",
        )
        self.btn_export_dark_gif.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_export_trans_gif = tk.Button(
            gif_row,
            text="Transparent GIF",
            command=lambda: self._export_showcase_gif(transparent=True),
            bg=BG_INPUT,
            fg=TEXT_MAIN,
            activebackground="#2d333b",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=7,
            cursor="hand2",
        )
        self.btn_export_trans_gif.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # ---------------- RIGHT PANEL: 4 Clean Focused Tabs ----------------
        right = tk.Frame(outer, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=14)
        right.grid(row=0, column=1, sticky="nsew")

        self.notebook = ttk.Notebook(right, style="Cyber.TNotebook")
        self.notebook.pack(fill="both", expand=True)

        tab_colors = tk.Frame(self.notebook, bg=BG_CARD, padx=8, pady=10)
        tab_pointer = tk.Frame(self.notebook, bg=BG_CARD, padx=8, pady=10)
        tab_addons = tk.Frame(self.notebook, bg=BG_CARD, padx=8, pady=10)
        tab_trail = tk.Frame(self.notebook, bg=BG_CARD, padx=8, pady=10)
        tab_clicks = tk.Frame(self.notebook, bg=BG_CARD, padx=8, pady=10)

        self.notebook.add(tab_colors, text="  Colors  ")
        self._tab_pointer = tab_pointer
        self.notebook.add(tab_pointer, text="  Pattern  ")
        self.notebook.add(tab_addons, text="  Size & Add-ons  ")
        self.notebook.add(tab_trail, text="  Trail  ")
        self.notebook.add(tab_clicks, text="  Clicks & Audio  ")

        self.color_btns: dict[str, tk.Button] = {}
        self.preset_btns: dict[str, tk.Button] = {}
        self._preset_icons: dict[str, ImageTk.PhotoImage] = {}

        # === TAB 1: Colors & Themes ===
        self._section(tab_colors, "Theme Presets", top=0)
        tk.Label(
            tab_colors,
            text="Themes with an icon have animated borders (hover any theme for details).",
            bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9), anchor="w", justify="left", wraplength=620,
        ).pack(anchor="w", fill="x", pady=(0, 5))

        preset_frame = tk.Frame(tab_colors, bg=BG_CARD)
        preset_frame.pack(fill="x", pady=(0, 6))
        for idx, (key, pdata) in enumerate(PRESETS.items()):
            r, c = divmod(idx, 4)
            preset_frame.grid_columnconfigure(c, weight=1)
            bstyle = pdata.get("border_style", "classic")
            icon_style = bstyle if bstyle != "classic" else (pdata.get("default_outside_effect") or "")
            btn_kwargs = dict(
                command=lambda k=key: self._select_preset(k),
                bg=BG_INPUT,
                fg=pdata["secondary_color"],
                activebackground="#2d333b",
                activeforeground="#ffffff",
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                pady=5,
                padx=5,
                cursor="hand2",
            )
            if icon_style:
                ic_pil = make_border_icon_pil(
                    icon_style,
                    pdata.get("border_color") or pdata["secondary_color"],
                    pdata.get("border_color_2") or pdata["primary_color"],
                    size=16,
                )
                tk_ic = ImageTk.PhotoImage(ic_pil)
                self._preset_icons[key] = tk_ic
                btn = tk.Button(
                    preset_frame,
                    text=f" {pdata['label']}",
                    image=tk_ic,
                    compound="left",
                    anchor="w",
                    **btn_kwargs,
                )
            else:
                btn = tk.Button(
                    preset_frame,
                    text=f"   {pdata['label']}",
                    anchor="w",
                    **btn_kwargs,
                )
            btn.grid(row=r, column=c, sticky="ew", padx=2, pady=2)
            btn.bind("<Enter>", lambda _e, k=key: self._show_theme_hover(k))
            btn.bind("<Leave>", lambda _e: self._show_theme_hover(None))
            self.preset_btns[key] = btn

        self.theme_hover_lbl = tk.Label(
            tab_colors,
            text="",
            bg=BG_ROOT,
            fg=TEXT_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
            wraplength=620,
            padx=8,
            pady=5,
        )
        self.theme_hover_lbl.pack(fill="x", pady=(0, 8))

        self._section(tab_colors, "Custom Cursor Colors", top=2)
        colors_frame = tk.Frame(tab_colors, bg=BG_CARD)
        colors_frame.pack(fill="x", pady=(2, 0))
        color_specs = [
            ("border_color", "Border Rim"),
            ("secondary_color", "Inside Pattern"),
            ("primary_color", "Aura & Accent"),
            ("body_color", "Blade Fill"),
            ("core_color", "Shine Glint"),
        ]
        for idx, (ckey, clabel) in enumerate(color_specs):
            colors_frame.grid_columnconfigure(idx, weight=1)
            cell = tk.Frame(colors_frame, bg=BG_CARD)
            cell.grid(row=0, column=idx, sticky="ew", padx=3, pady=2)
            tk.Label(cell, text=clabel, bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 8, "bold")).pack(anchor="w")
            b = tk.Button(
                cell,
                text="",
                command=lambda k=ckey: self._pick_color(k, is_cursor_part=True),
                relief="flat",
                font=("Consolas", 8, "bold"),
                pady=6,
                cursor="hand2",
            )
            b.pack(fill="x", pady=(2, 0))
            self.color_btns[ckey] = b

        # === TAB 2: Pattern & Aura ===
        self._section(tab_pointer, "Inside Blade Pattern", top=0)
        tk.Label(
            tab_pointer,
            text="Animated geometry inside the cursor body (tinted by Pattern & Border Color).",
            bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 6))

        self.seg_pattern = SegmentedChoice(
            tab_pointer,
            [
                ("prism", "Prism Fractal"),
                ("quantum", "Quantum Blade"),
                ("circuit", "Cyber Circuit"),
                ("plasma", "Plasma Veins"),
                ("hex", "Hex Honeycomb"),
                ("galaxy", "Nebula Stars"),
                ("matrix_code", "Matrix Rain"),
                ("lava", "Molten Cracks"),
                ("radar_rings", "Concentric Pulse"),
                ("chevron_flow", "Hyper Chevrons"),
                ("carbon", "Carbon Weave"),
                ("vortex_spin", "Spiral Galaxy"),
                ("holo_scan", "Holo Scanlines"),
                ("diamond_quilt", "Diamond Lattice"),
                ("voronoi_ice", "Shattered Ice"),
                ("solid", "Clean Solid"),
            ],
            columns=4,
            on_change=self._on_pattern_change,
            compact=True,
        )
        self.seg_pattern.pack(fill="x", pady=(0, 16))

        # === TAB 2.5: Size & Add-ons ===
        self._section(tab_addons, "Cursor Size", top=0)
        tk.Label(
            tab_addons,
            text="Resizes your live Windows pointer instantly (32px = Windows 1x default).",
            bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 6))

        self.sl_cursor_size = CyberSlider(
            tab_addons, "Cursor Scale", 24, 192, 4,
            lambda v: f"{int(round(v))} px ({v / 32.0:.2f}x)",
            self._on_cursor_size_change,
        )
        self.sl_cursor_size.pack(fill="x", pady=(0, 8))

        sz_presets = tk.Frame(tab_addons, bg=BG_CARD)
        sz_presets.pack(fill="x", pady=(0, 14))
        for idx, (px_val, px_lbl) in enumerate([
            (24, "Tiny (24px)"),
            (32, "Default (32px)"),
            (48, "Medium (48px)"),
            (64, "Large (64px)"),
            (96, "Huge (96px)"),
            (160, "Giant (160px)"),
        ]):
            sz_presets.grid_columnconfigure(idx, weight=1)
            tk.Button(
                sz_presets,
                text=px_lbl,
                command=lambda v=px_val: self._set_cursor_size(v),
                bg=BG_INPUT,
                fg=TEXT_MAIN,
                activebackground="#1c2a47",
                activeforeground="#ffffff",
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                pady=5,
                cursor="hand2",
            ).grid(row=0, column=idx, sticky="ew", padx=2)

        self._section(tab_addons, "Cursor Add-on", top=4)
        tk.Label(
            tab_addons,
            text="Append extra animated modules around the cursor without changing the cursor blade itself.",
            bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 8))

        self.addon_btns: dict[str, tk.Button] = {}
        addon_specs = [
            ("quantum_gears", "Quantum Gears", "Ratchets cursor ticks + heel gears & pumping connecting piston"),
            ("quantum_tesseract", "Quantum Tesseract", "Peels out twin 4D chromatic ghost clones linked by hypercube struts"),
            ("astral_astrolabe", "Astral Astrolabe", "Asymmetric brass/cyan sextant caliper + sighting beam from tip"),
            ("void_sigil", "Void Runic Sigil", "Phase-blinks cursor translucent while eldritch chains tether a void tear"),
            ("plasma_wings", "Seraph Wings", "Sculpted asymmetric Valkyrie pinions unfurling behind upper shoulder"),
            ("shrine_torii", "Cursed Sever & Ofuda", "Shears cursor across a slash fault + floating enchanted Ofuda talismans"),
            ("graviton_vortex", "Graviton Vortex", "Real black hole lensing warps cursor patterns + relativistic jets"),
            ("chrono_pendulum", "Chronoweave", "Unpredictable 20-30s time procs: rewind, overdrive speed-up & slow-mo dilation"),
            ("dna_helix", "Bio-Gene Conduit", "Intertwined double helix firing luminous pulses up the cursor spine"),
            ("orbital_satellites", "Orbital Drones", "Chevron escort drones firing charge lasers into the cursor tip"),
            ("aurora_ribbon", "Aurora Streamers", "Twin S-curve comet-tail silk ribbons streaming off wingtip & heel"),
            ("lightning_tesla", "Tesla Electrified", "Electrifies cursor blade, tip, and motion wake with branching jagged arcs"),
            ("lotus_mandala", "Origami Lotus Fan", "Asymmetric 5-petal spear fan blooming gracefully from back flank"),
            ("radar_sweep", "Tactical HUD Lock", "Tip targeting brackets + oscillating side sonar telemetry gauge"),
            ("frost_crystal", "Cryo Stasis Blade", "Freezes animation mid-cycle, grows icicle barbs & drops ice sparkles"),
            ("phoenix_plume", "Wildfire Sheath", "Turbulent upward-licking flames engulfing blade edges + rising embers"),
            ("hex_shield", "Aegis Hex Deflector", "Curved concave hex-armor energy shield sweeping shockwaves"),
            ("musical_eq", "Bass & Oscilloscope", "Subwoofer beat-pumping cursor scale + slanted EQ fins & spine waveform"),
            ("atom_nucleus", "Magnetic Dipole", "Tip-to-tail butterfly magnetic flux loops with racing quarks"),
            ("eclipse_corona", "Solar Occultation", "Umbral eclipse shadow + prominence arches & tip diamond-ring flare"),
        ]
        addon_grid = tk.Frame(tab_addons, bg=BG_CARD)
        addon_grid.pack(fill="x", pady=(0, 6))
        for idx, (aid, alabel, adesc) in enumerate(addon_specs):
            r, c = divmod(idx, 4)
            addon_grid.grid_columnconfigure(c, weight=1)
            b = tk.Button(
                addon_grid,
                text=alabel,
                command=lambda k=aid: self._toggle_addon(k),
                bg=BG_INPUT,
                fg=TEXT_MUTED,
                activebackground="#2d333b",
                activeforeground="#ffffff",
                relief="flat",
                anchor="w",
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=6,
                cursor="hand2",
            )
            b.grid(row=r, column=c, sticky="ew", padx=2, pady=2)
            b.bind("<Enter>", lambda _e, d=adesc: None if is_standalone_shape_cfg(self.cfg) else self.addon_desc_lbl.configure(text=d, fg=TEXT_MAIN))
            b.bind("<Leave>", lambda _e: None if is_standalone_shape_cfg(self.cfg) else self.addon_desc_lbl.configure(text="Hover any add-on for details (1 active at a time).", fg=TEXT_MUTED))
            self.addon_btns[aid] = b

        self.addon_desc_lbl = tk.Label(
            tab_addons,
            text="Hover any add-on for details (1 active at a time).",
            bg=BG_ROOT,
            fg=TEXT_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
            wraplength=580,
            padx=8,
            pady=5,
        )
        self.addon_desc_lbl.pack(fill="x", pady=(0, 6))

        self.btn_celestial_exclusive = tk.Button(
            tab_addons,
            text="Celestial Cosmos (Celestial Nebula Exclusive)",
            command=lambda: self._on_outside_change(
                "none" if self.cfg.get("outside_effect") == "celestial_cosmos" else "celestial_cosmos"
            ),
            bg=BG_INPUT,
            fg=TEXT_MUTED,
            activebackground="#2e2447",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=7,
            cursor="hand2",
        )
        self.btn_celestial_exclusive.pack(fill="x", pady=(4, 6))

        tk.Button(
            tab_addons,
            text="Clear All Add-ons",
            command=self._clear_addons,
            bg=BG_INPUT,
            fg=TEXT_MUTED,
            activebackground="#2d333b",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            pady=6,
            cursor="hand2",
        ).pack(anchor="e", pady=(2, 0))

        # === TAB 3: Mouse Trail ===
        self._section(tab_trail, "Trail Style", top=0)
        self.seg_trail = SegmentedChoice(
            tab_trail,
            TRAIL_CATALOG,
            columns=4,
            on_change=self._on_trail_style_change,
            compact=True,
        )
        self.seg_trail.pack(fill="x", pady=(2, 6))

        # Exclusive Crimson Katana trail button — ONLY shown when Crimson Katana is selected!
        self.dismantle_trail_wrap = tk.Frame(tab_trail, bg=BG_CARD)
        self.btn_dismantle_trail_exclusive = tk.Button(
            self.dismantle_trail_wrap,
            text="Malevolent Dismantle Slash (Crimson Katana Exclusive)",
            command=lambda: self._on_trail_style_change("dismantle_slash"),
            bg="#261218",
            fg="#fda4af",
            activebackground="#3d1822",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=7,
            cursor="hand2",
        )
        self.btn_dismantle_trail_exclusive.pack(fill="x")
        self.dismantle_trail_wrap.pack(fill="x", pady=(0, 8))

        tcol_row = tk.Frame(tab_trail, bg=BG_CARD)
        tcol_row.pack(fill="x", pady=(0, 8))
        tk.Label(tcol_row, text="Trail Color", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(anchor="w")
        b_tcol = tk.Button(
            tcol_row,
            text="",
            command=lambda: self._pick_color("trail_color", is_cursor_part=False),
            relief="flat",
            font=("Consolas", 9, "bold"),
            pady=5,
            cursor="hand2",
        )
        b_tcol.pack(fill="x", pady=(2, 0))
        self.color_btns["trail_color"] = b_tcol

        tsl_grid = tk.Frame(tab_trail, bg=BG_CARD)
        tsl_grid.pack(fill="x", pady=(2, 0))
        tsl_grid.grid_columnconfigure(0, weight=1)
        tsl_grid.grid_columnconfigure(1, weight=1)

        self.sl_trail_len = CyberSlider(
            tsl_grid, "Trail Duration", 0.08, 0.55, 0.02,
            lambda v: f"{v:.2f} s", self._on_live_slider_change,
        )
        self.sl_trail_len.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.sl_trail_op = CyberSlider(
            tsl_grid, "Trail Opacity", 0.15, 1.0, 0.05,
            lambda v: f"{int(round(v * 100))}%", self._on_live_slider_change,
        )
        self.sl_trail_op.grid(row=0, column=1, sticky="ew", padx=(8, 0))

        # === TAB 4: Clicks & Audio ===
        self._section(tab_clicks, "Click Ripple Style", top=0)
        self.seg_ripple = SegmentedChoice(
            tab_clicks,
            RIPPLE_CATALOG,
            columns=5,
            on_change=self._on_ripple_style_change,
            compact=True,
        )
        self.seg_ripple.pack(fill="x", pady=(2, 6))

        # Exclusive Crimson Katana click effect button — ONLY shown when Crimson Katana is selected!
        self.cleave_ripple_wrap = tk.Frame(tab_clicks, bg=BG_CARD)
        self.btn_cleave_ripple_exclusive = tk.Button(
            self.cleave_ripple_wrap,
            text="Malevolent Cleave & WCS (Crimson Katana Exclusive)",
            command=lambda: self._on_ripple_style_change("cleave_impact"),
            bg="#261218",
            fg="#fda4af",
            activebackground="#3d1822",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=7,
            cursor="hand2",
        )
        self.btn_cleave_ripple_exclusive.pack(fill="x")
        self.cleave_ripple_wrap.pack(fill="x", pady=(0, 8))

        rcols = tk.Frame(tab_clicks, bg=BG_CARD)
        rcols.pack(fill="x", pady=(0, 6))
        rcols.grid_columnconfigure(0, weight=1)
        rcols.grid_columnconfigure(1, weight=1)
        for idx, (rk, rl) in enumerate([("ripple_color", "Left Click Color"), ("ripple_right_color", "Right Click Color")]):
            cbox = tk.Frame(rcols, bg=BG_CARD)
            cbox.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 6, 0))
            tk.Label(cbox, text=rl, bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(anchor="w")
            rb = tk.Button(
                cbox,
                text="",
                command=lambda k=rk: self._pick_color(k, is_cursor_part=False),
                relief="flat",
                font=("Consolas", 9, "bold"),
                pady=4,
                cursor="hand2",
            )
            rb.pack(fill="x", pady=(2, 0))
            self.color_btns[rk] = rb

        sl_grid = tk.Frame(tab_clicks, bg=BG_CARD)
        sl_grid.pack(fill="x", pady=(0, 4))
        for col_i in range(3):
            sl_grid.grid_columnconfigure(col_i, weight=1)

        self.sl_ripple_size = CyberSlider(
            sl_grid, "Size", 12, 56, 2,
            lambda v: f"{int(round(v))} px", self._on_live_slider_change,
        )
        self.sl_ripple_size.grid(row=0, column=0, sticky="ew", padx=(0, 6), pady=2)

        self.sl_ripple_dur = CyberSlider(
            sl_grid, "Duration", 0.14, 0.60, 0.02,
            lambda v: f"{v:.2f} s", self._on_live_slider_change,
        )
        self.sl_ripple_dur.grid(row=0, column=1, sticky="ew", padx=3, pady=2)

        self.sl_ripple_op = CyberSlider(
            sl_grid, "Opacity", 0.20, 1.0, 0.05,
            lambda v: f"{int(round(v * 100))}%", self._on_live_slider_change,
        )
        self.sl_ripple_op.grid(row=0, column=2, sticky="ew", padx=(6, 0), pady=2)

        self._section(tab_clicks, "Audio", top=4)
        aud_row = tk.Frame(tab_clicks, bg=BG_CARD)
        aud_row.pack(fill="x", pady=(0, 4))
        self.var_sound = tk.BooleanVar()
        tk.Checkbutton(
            aud_row,
            text="Click Sound Effects",
            variable=self.var_sound,
            command=self._on_sound_toggle,
            bg=BG_CARD, fg=TEXT_MAIN, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground=TEXT_MAIN,
            font=("Segoe UI", 9), cursor="hand2",
        ).pack(side="left", padx=(0, 16))

        self.var_bgm = tk.BooleanVar()
        tk.Checkbutton(
            aud_row,
            text="Studio Background Music",
            variable=self.var_bgm,
            command=self._on_bgm_change,
            bg=BG_CARD, fg=TEXT_MAIN, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground=TEXT_MAIN,
            font=("Segoe UI", 9), cursor="hand2",
        ).pack(side="left")

        self.sl_bgm_vol = CyberSlider(
            tab_clicks, "Music Volume", 0.05, 1.0, 0.05,
            lambda v: f"{int(round(v * 100))}%", self._on_bgm_vol_change,
        )
        self.sl_bgm_vol.pack(fill="x", pady=(2, 0))

    def _section(self, parent, title: str, top: int = 8):
        tk.Label(parent, text=title, bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(top, 4))

    def _sync_ui_from_cfg(self):
        self._syncing = True
        try:
            for k, btn in self.color_btns.items():
                raw_hx = self.cfg.get(k, "")
                if k == "border_color" and not raw_hx:
                    hx = self.cfg["secondary_color"]
                    label_txt = "Auto"
                else:
                    hx = raw_hx or self.cfg["secondary_color"]
                    label_txt = hx
                r, g, b = int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                fg = "#060b14" if lum > 145 else "#ffffff"
                btn.configure(bg=hx, fg=fg, text=label_txt)

            for key, btn in self.preset_btns.items():
                active = self.cfg.get("preset") == key
                btn.configure(
                    highlightthickness=2 if active else 1,
                    highlightbackground=ACCENT if active else BORDER,
                    bg="#243040" if active else BG_INPUT,
                )

            self.seg_pattern.set(self.cfg["pattern"], notify=False)
            self.sl_cursor_size.set(self.cfg.get("cursor_size", 64), notify=False)
            self._refresh_addon_buttons()
            self._refresh_celestial_exclusive_btn()
            self.seg_trail.set(self.cfg["trail_style"], notify=False, allow_none=True)
            self._refresh_dismantle_trail_exclusive_btn()
            self.seg_ripple.set(self.cfg["ripple_style"], notify=False, allow_none=True)
            self._refresh_cleave_ripple_exclusive_btn()

            self.sl_trail_len.set(self.cfg["trail_length"], notify=False)
            self.sl_trail_op.set(self.cfg["trail_opacity"], notify=False)
            self.sl_ripple_size.set(self.cfg["ripple_size"], notify=False)
            self.sl_ripple_dur.set(self.cfg["ripple_duration"], notify=False)
            self.sl_ripple_op.set(self.cfg["ripple_opacity"], notify=False)
            self.sl_bgm_vol.set(self.cfg.get("bgm_volume", 0.45), notify=False)

            self.var_sound.set(bool(self.cfg["sound_enabled"]))
            self.var_bgm.set(bool(self.cfg.get("bgm_enabled", True)))
            self._refresh_bgm_button()
            self._refresh_synergy_panel()
            is_standalone = is_standalone_shape_cfg(self.cfg)
            if hasattr(self, "_tab_pointer"):
                try:
                    if is_standalone:
                        if str(self.notebook.select()) == str(self._tab_pointer):
                            self.notebook.select(0)
                        self.notebook.tab(self._tab_pointer, state="hidden")
                    else:
                        self.notebook.tab(self._tab_pointer, state="normal")
                except Exception:
                    pass
        finally:
            self._syncing = False

    def _show_theme_hover(self, key: str | None):
        target = key if key in PRESETS else self.cfg.get("preset")
        pdata = PRESETS.get(target)
        if not pdata:
            self.theme_hover_lbl.configure(text="Custom colors active.", fg=TEXT_MUTED)
            return
        bstyle = pdata.get("border_style", "classic")
        blabel = BORDER_LABELS.get(bstyle, bstyle)
        sig = pdata.get("signature")
        if bstyle != "classic" and sig:
            txt = f"{pdata['label']}  •  Border: {blabel}  •  {sig}"
            col = ACCENT if key else TEXT_MAIN
        elif sig:
            txt = f"{pdata['label']}  •  Border: {blabel}  •  {sig}"
            col = ACCENT if key else TEXT_MAIN
        else:
            txt = f"{pdata['label']}  •  Border: {blabel} (Classic)"
            col = TEXT_MUTED
        self.theme_hover_lbl.configure(text=txt, fg=col)

    def _refresh_synergy_panel(self):
        preset = self.cfg.get("preset", "")
        pdata = PRESETS.get(preset)
        sig = pdata.get("signature") if pdata else None
        bstyle = pdata.get("border_style", "classic") if pdata else self.cfg.get("border_style", "classic")
        blabel = BORDER_LABELS.get(bstyle, bstyle)
        if sig and bstyle != "classic":
            self.sig_lbl.configure(text=f"Border: {blabel}  •  {sig}", fg=ACCENT)
        elif sig:
            self.sig_lbl.configure(text=f"Exclusive: {sig}", fg=ACCENT)
        elif preset == "cyber_prism":
            self.sig_lbl.configure(text=f"{pdata['label']} — Classic Theme", fg=TEXT_MUTED)
        else:
            self.sig_lbl.configure(text="Custom Palette Mode", fg=TEXT_MUTED)
        self._show_theme_hover(None)

        active = get_active_synergies(self.cfg)
        if active:
            lines = [f"Synergy: {title} — {desc}" for _k, title, desc in active]
            self.syn_lbl.configure(text="\n".join(lines), fg=WARN_COLOR, font=("Segoe UI", 8, "bold"))
            self.synergy_box.configure(highlightbackground=WARN_COLOR, bg="#1c1917")
            self.sig_lbl.configure(bg="#1c1917")
            self.syn_lbl.configure(bg="#1c1917")
        else:
            hints = get_theme_synergy_hints(preset)
            if hints:
                self.syn_lbl.configure(
                    text="Synergy combo: " + "  |  ".join(hints),
                    fg=TEXT_MUTED,
                    font=("Segoe UI", 8),
                )
            else:
                self.syn_lbl.configure(text="Select a theme with combos to unlock mutated effects.", fg=TEXT_MUTED, font=("Segoe UI", 8))
            self.synergy_box.configure(highlightbackground=BORDER, bg=BG_ROOT)
            self.sig_lbl.configure(bg=BG_ROOT)
            self.syn_lbl.configure(bg=BG_ROOT)

    def _refresh_celestial_exclusive_btn(self):
        is_cel = self.cfg.get("preset") == "celestial_nebula"
        active = is_cel and self.cfg.get("outside_effect") == "celestial_cosmos"
        if is_cel:
            self.btn_celestial_exclusive.configure(
                state="normal",
                text="Celestial Cosmos — Iron Star → Nameless Sun → Black Hole  [ACTIVE]" if active else "Celestial Cosmos — Iron Star → Nameless Sun → Black Hole  (Celestial Exclusive)",
                bg="#2e2447" if active else "#1f1b2e",
                fg="#ffffff" if active else "#c4b5ff",
                highlightthickness=2 if active else 1,
                highlightbackground="#d90429" if active else "#49377a",
                cursor="hand2",
            )
        else:
            self.btn_celestial_exclusive.configure(
                state="disabled",
                text="Celestial Cosmos  (Switch to Celestial Nebula theme to unlock)",
                bg=BG_ROOT,
                fg=TEXT_MUTED,
                highlightthickness=1,
                highlightbackground=BORDER,
                cursor="arrow",
            )

    def _refresh_dismantle_trail_exclusive_btn(self):
        preset = self.cfg.get("preset")
        cur_t = self.cfg.get("trail_style")
        if preset == "crimson_katana":
            active = cur_t == "dismantle_slash"
            if not self.dismantle_trail_wrap.winfo_ismapped():
                self.dismantle_trail_wrap.pack(fill="x", pady=(0, 8), after=self.seg_trail)
            self.btn_dismantle_trail_exclusive.configure(
                command=lambda: self._on_trail_style_change("dismantle_slash"),
                text="Razor-Glass Hairline — Surgical Cut Trace  [ACTIVE]"
                if active
                else "Razor-Glass Hairline  (Crimson Katana Exclusive)",
                bg="#36141d" if active else "#211317",
                fg="#ffffff" if active else "#fda4af",
                activebackground="#421c24",
                highlightthickness=2 if active else 1,
                highlightbackground="#f43f5e" if active else "#6b2333",
            )
        elif preset == "cyber_prism":
            active = cur_t == "prism_beam"
            if not self.dismantle_trail_wrap.winfo_ismapped():
                self.dismantle_trail_wrap.pack(fill="x", pady=(0, 8), after=self.seg_trail)
            self.btn_dismantle_trail_exclusive.configure(
                command=lambda: self._on_trail_style_change("prism_beam"),
                text="Prismatic Refraction Beam — Chromatic Split Rails  [ACTIVE]"
                if active
                else "Prismatic Refraction Beam  (Cyber Prism Exclusive)",
                bg=ACCENT_DARK if active else "#13202e",
                fg="#ffffff" if active else "#7dd3fc",
                activebackground="#124a6e",
                highlightthickness=2 if active else 1,
                highlightbackground=ACCENT if active else "#24557a",
            )
        elif preset in ("tesseract_4d", "experimental_cube", "experimental_cube_v2", "experimental_cube_v3", "experimental_photo", "replica_cube"):
            active = cur_t == "hypercube_trail"
            if not self.dismantle_trail_wrap.winfo_ismapped():
                self.dismantle_trail_wrap.pack(fill="x", pady=(0, 8), after=self.seg_trail)
            self.btn_dismantle_trail_exclusive.configure(
                command=lambda: self._on_trail_style_change("hypercube_trail"),
                text="4D Mirror-Dimension Wake — Shattered Glass & Crystal Echoes  [ACTIVE]"
                if active
                else "4D Mirror-Dimension Wake  (4D Tesseract Exclusive)",
                bg="#102234" if active else "#0c1824",
                fg="#ffffff" if active else "#9ceeff",
                activebackground="#193550",
                highlightthickness=2 if active else 1,
                highlightbackground="#58e8ff" if active else "#214b66",
            )
        elif preset == "black_hole":
            active = cur_t == "event_horizon_wake"
            if not self.dismantle_trail_wrap.winfo_ismapped():
                self.dismantle_trail_wrap.pack(fill="x", pady=(0, 8), after=self.seg_trail)
            self.btn_dismantle_trail_exclusive.configure(
                command=lambda: self._on_trail_style_change("event_horizon_wake"),
                text="Gravitational Lensing Wake — Accretion Helices & Micro-Voids  [ACTIVE]"
                if active
                else "Gravitational Lensing Wake  (Black Hole Exclusive)",
                bg="#281408" if active else "#1a0e06",
                fg="#ffffff" if active else "#ffd078",
                activebackground="#3d1e0c",
                highlightthickness=2 if active else 1,
                highlightbackground="#ffd078" if active else "#6b3814",
            )
        else:
            if self.dismantle_trail_wrap.winfo_ismapped():
                self.dismantle_trail_wrap.pack_forget()

    def _refresh_cleave_ripple_exclusive_btn(self):
        preset = self.cfg.get("preset")
        cur_r = self.cfg.get("ripple_style")
        if preset == "crimson_katana":
            active = cur_r == "cleave_impact"
            if not self.cleave_ripple_wrap.winfo_ismapped():
                self.cleave_ripple_wrap.pack(fill="x", pady=(0, 8), after=self.seg_ripple)
            self.btn_cleave_ripple_exclusive.configure(
                command=lambda: self._on_ripple_style_change("cleave_impact"),
                text="Malevolent Cleave (L-Click) & WCS (R-Click)  [ACTIVE]"
                if active
                else "Malevolent Cleave & WCS  (Crimson Katana Exclusive)",
                bg="#36141d" if active else "#211317",
                fg="#ffffff" if active else "#fda4af",
                activebackground="#421c24",
                highlightthickness=2 if active else 1,
                highlightbackground="#f43f5e" if active else "#6b2333",
            )
        elif preset == "cyber_prism":
            active = cur_r == "prism_shatter"
            if not self.cleave_ripple_wrap.winfo_ismapped():
                self.cleave_ripple_wrap.pack(fill="x", pady=(0, 8), after=self.seg_ripple)
            self.btn_cleave_ripple_exclusive.configure(
                command=lambda: self._on_ripple_style_change("prism_shatter"),
                text="Prism Lock-On (L-Click) & Overclock (R-Click)  [ACTIVE]"
                if active
                else "Prismatic Shatter & Overclock  (Cyber Prism Exclusive)",
                bg=ACCENT_DARK if active else "#13202e",
                fg="#ffffff" if active else "#7dd3fc",
                activebackground="#124a6e",
                highlightthickness=2 if active else 1,
                highlightbackground=ACCENT if active else "#24557a",
            )
        elif preset in ("tesseract_4d", "experimental_cube", "experimental_cube_v2", "experimental_cube_v3", "experimental_photo", "replica_cube"):
            active = cur_r == "tesseract_collapse"
            if not self.cleave_ripple_wrap.winfo_ismapped():
                self.cleave_ripple_wrap.pack(fill="x", pady=(0, 8), after=self.seg_ripple)
            self.btn_cleave_ripple_exclusive.configure(
                command=lambda: self._on_ripple_style_change("tesseract_collapse"),
                text="4D Mirror Iris (L-Click) & Rose-Core Rift (R-Click)  [ACTIVE]"
                if active
                else "4D Mirror Iris & Rose-Core Rift  (4D Tesseract Exclusive)",
                bg="#102234" if active else "#0c1824",
                fg="#ffffff" if active else "#9ceeff",
                activebackground="#193550",
                highlightthickness=2 if active else 1,
                highlightbackground="#58e8ff" if active else "#214b66",
            )
        elif preset == "black_hole":
            active = cur_r == "singularity_collapse"
            if not self.cleave_ripple_wrap.winfo_ismapped():
                self.cleave_ripple_wrap.pack(fill="x", pady=(0, 8), after=self.seg_ripple)
            self.btn_cleave_ripple_exclusive.configure(
                command=lambda: self._on_ripple_style_change("singularity_collapse"),
                text="Hawking Collapse (L-Click) & Quasar Rift (R-Click)  [ACTIVE]"
                if active
                else "Hawking Collapse & Quasar Rift  (Black Hole Exclusive)",
                bg="#281408" if active else "#1a0e06",
                fg="#ffffff" if active else "#ffd078",
                activebackground="#3d1e0c",
                highlightthickness=2 if active else 1,
                highlightbackground="#ffd078" if active else "#6b3814",
            )
        else:
            if self.cleave_ripple_wrap.winfo_ismapped():
                self.cleave_ripple_wrap.pack_forget()

    def _refresh_bgm_button(self):
        on = bool(self.cfg.get("bgm_enabled", True))
        self.btn_bgm_quick.configure(
            text="Stop Music" if on else "Play Music",
            bg="#2d161b" if on else BG_INPUT,
            fg="#fda4af" if on else TEXT_MUTED,
            activebackground="#421c24" if on else "#2d333b",
        )

    def _refresh_cursor_preview_cache(self):
        """Render frame 0 immediately (~6ms), then multithread-fill exact 30 FPS sprites matching the live .ani!"""
        self._preview_gen_token += 1
        token = self._preview_gen_token
        cfg_snap = dict(self.cfg)
        raw_sz = max(24, min(192, int(cfg_snap.get("cursor_size", 32))))
        prev_px = max(24, min(256, int(round(raw_sz * _get_dpi_scale()))))
        hx, hy = get_pointer_hotspot(cfg_snap)
        self._preview_hotspot = (
            max(0, min(prev_px - 1, round(hx * prev_px / 64.0))),
            max(0, min(prev_px - 1, round(hy * prev_px / 64.0))),
        )

        phase_plan: list[float] | None = None
        seq_plan: list[int] | None = None
        if cfg_snap.get("preset") == "celestial_nebula" and cfg_snap.get("outside_effect") == "celestial_cosmos":
            n_prev = 240
            self._preview_fps = 60.0
        elif cfg_snap.get("border_style") == "dismantle":
            phase_plan, seq_plan, _ = _build_dismantle_ani_plan("arrow")
            n_prev = len(phase_plan)
            self._preview_fps = 30.0
        elif cfg_snap.get("border_style") == "prism_refract":
            n_prev = 180
            self._preview_fps = 60.0
        elif cfg_snap.get("border_style") == "experimental_photo":
            n_prev = 1
            self._preview_fps = 10.0
        elif cfg_snap.get("border_style") in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "replica_mirror", "event_horizon"):
            n_prev = 60
            self._preview_fps = 30.0
        else:
            n_prev = 120
            self._preview_fps = 60.0

        direct_4d = cfg_snap.get("border_style") in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "experimental_photo", "replica_mirror", "event_horizon")
        src_px = prev_px if direct_4d else (64 if prev_px <= 48 else (96 if prev_px <= 96 else 128))
        if not self._preview_tk_frames:
            p0 = phase_plan[0] if phase_plan is not None else None
            im0 = render_violent_prism_frame(src_px, 0, n_prev, mode="arrow", cfg=cfg_snap, phase_override=p0)
            if src_px != prev_px:
                im0 = im0.resize((prev_px, prev_px), Image.Resampling.LANCZOS)
                if prev_px <= 64:
                    im0 = im0.filter(SHARPEN_PREVIEW)
            self._preview_frames = [im0]
            self._preview_tk_frames = [ImageTk.PhotoImage(im0)]
            self._preview_seq = None
            self._last_cur_idx = -1
        else:
            im0 = None

        def fill_anim():
            try:
                eff_kind = cfg_snap.get("outside_effect", "none")
                _get_static_geo(src_px, "arrow", eff_kind)
                # Cap preview thread pool cleanly so Tk's 60 FPS UI thread never starves for CPU
                workers = min(4, max(2, (os.cpu_count() or 4) // 2))

                def _r_one(idx: int) -> Image.Image:
                    p_ov = phase_plan[idx] if phase_plan is not None else None
                    im = render_violent_prism_frame(src_px, idx, n_prev, mode="arrow", cfg=cfg_snap, phase_override=p_ov)
                    if src_px == prev_px:
                        return im
                    im = im.resize((prev_px, prev_px), Image.Resampling.LANCZOS)
                    return im.filter(SHARPEN_PREVIEW) if prev_px <= 64 else im

                with ThreadPoolExecutor(max_workers=workers) as ex:
                    first_im = im0 if im0 is not None else _r_one(0)
                    if n_prev > 30 and seq_plan is None:
                        # Strided full-360° quick pass first so preview NEVER plays half a loop and snaps back!
                        stride = max(2, n_prev // 15)
                        q_idx = [i for i in range(stride, n_prev, stride)]
                        q_frames_map = {0: first_im}
                        for k_idx, im_q in zip(q_idx, ex.map(_r_one, q_idx)):
                            q_frames_map[k_idx] = im_q
                        if token != self._preview_gen_token or self._closed:
                            return
                        ordered_k = sorted(q_frames_map)
                        q_list = [q_frames_map[k] for k in ordered_k]
                        k_to_pos = {k: p for p, k in enumerate(ordered_k)}
                        q_seq = [k_to_pos[(i // stride) * stride if (i // stride) * stride in k_to_pos else ordered_k[-1]] for i in range(n_prev)]
                        self._ready_preview = (token, q_list, q_seq)
                        rem_idx = [i for i in range(1, n_prev) if i not in q_frames_map]
                        for k_idx, im_r in zip(rem_idx, ex.map(_r_one, rem_idx)):
                            q_frames_map[k_idx] = im_r
                        rest = [q_frames_map[i] for i in range(1, n_prev)]
                    elif n_prev > 30:
                        quick = list(ex.map(_r_one, range(1, 25)))
                        if token != self._preview_gen_token or self._closed:
                            return
                        self._ready_preview = (token, [first_im] + quick, None)
                        rest = quick + list(ex.map(_r_one, range(25, n_prev)))
                    else:
                        rest = list(ex.map(_r_one, range(1, n_prev)))
                if token != self._preview_gen_token or self._closed:
                    return
                self._ready_preview = (token, [first_im] + rest, seq_plan)

                if "chrono_pendulum" in (cfg_snap.get("addons") or []):
                    chrono_variants: dict[str, list[Image.Image]] = {}
                    for cm in ("rewind", "overdrive", "dilate"):
                        if token != self._preview_gen_token or self._closed:
                            return
                        cv = dict(cfg_snap)
                        cv["_chrono_mode"] = cm

                        def _rcm(idx: int, c_cfg=cv) -> Image.Image:
                            im = render_violent_prism_frame(src_px, idx, 18, mode="arrow", cfg=c_cfg).resize(
                                (prev_px, prev_px), Image.Resampling.LANCZOS
                            )
                            return im.filter(SHARPEN_PREVIEW) if prev_px <= 64 else im

                        with ThreadPoolExecutor(max_workers=workers) as ex_c:
                            chrono_variants[cm] = list(ex_c.map(_rcm, range(18)))
                    if token == self._preview_gen_token and not self._closed:
                        self._ready_chrono_previews = (token, chrono_variants)
                else:
                    self._ready_chrono_previews = (token, {})
            except Exception:
                pass

        threading.Thread(target=fill_anim, daemon=True).start()

    def _select_preset(self, key: str):
        p = PRESETS[key]
        self.cfg["preset"] = key
        for k in (
            "primary_color",
            "secondary_color",
            "border_color",
            "border_color_2",
            "border_style",
            "core_color",
            "body_color",
            "trail_color",
            "ripple_color",
            "ripple_right_color",
        ):
            self.cfg[k] = p[k]
        self.cfg["inside_colors"] = list(p.get("inside_colors", []))
        if p.get("default_outside_effect"):
            self.cfg["outside_effect"] = p["default_outside_effect"]
        elif self.cfg.get("outside_effect") == "celestial_cosmos":
            self.cfg["outside_effect"] = "none"
        if p.get("default_trail_style"):
            self.cfg["trail_style"] = p["default_trail_style"]
        elif self.cfg.get("trail_style") in ("dismantle_slash", "prism_beam", "hypercube_trail", "event_horizon_wake"):
            self.cfg["trail_style"] = "laser"
        if p.get("default_ripple_style"):
            self.cfg["ripple_style"] = p["default_ripple_style"]
        elif self.cfg.get("ripple_style") in ("cleave_impact", "prism_shatter", "tesseract_collapse", "singularity_collapse"):
            self.cfg["ripple_style"] = "subtle"
        if is_standalone_shape_cfg(p):
            self.cfg["addons"] = []
        self._sync_ui_from_cfg()
        self._refresh_cursor_preview_cache()
        self._on_cursor_appearance_edited()

    def _pick_color(self, key: str, is_cursor_part: bool):
        init_col = self.cfg.get(key) or self.cfg["secondary_color"]
        chosen = colorchooser.askcolor(color=init_col, title=f"Choose {key}")[1]
        if chosen:
            self.cfg[key] = chosen.lower()
            if key == "secondary_color":
                self.cfg["inside_colors"] = []
            elif key == "border_color":
                self.cfg["border_color_2"] = ""
            if is_cursor_part:
                self.cfg["preset"] = "custom"
                if self.cfg.get("outside_effect") == "celestial_cosmos":
                    self.cfg["outside_effect"] = "none"
                if self.cfg.get("trail_style") in ("dismantle_slash", "prism_beam", "hypercube_trail", "event_horizon_wake"):
                    self.cfg["trail_style"] = "laser"
                if self.cfg.get("ripple_style") in ("cleave_impact", "prism_shatter", "tesseract_collapse", "singularity_collapse"):
                    self.cfg["ripple_style"] = "subtle"
            self._sync_ui_from_cfg()
            if is_cursor_part:
                self._refresh_cursor_preview_cache()
                self._on_cursor_appearance_edited()
            else:
                self._schedule_live_save()

    def _on_pattern_change(self, val: str):
        if self._syncing:
            return
        self.cfg["pattern"] = val
        self._refresh_synergy_panel()
        self._refresh_cursor_preview_cache()
        self._on_cursor_appearance_edited()

    def _on_outside_change(self, val: str):
        if self._syncing:
            return
        if val == "celestial_cosmos" and self.cfg.get("preset") != "celestial_nebula":
            return
        self.cfg["outside_effect"] = val
        self._refresh_celestial_exclusive_btn()
        self._refresh_synergy_panel()
        self._refresh_cursor_preview_cache()
        self._on_cursor_appearance_edited()

    def _on_cursor_appearance_edited(self):
        self.cfg = save_config(self.cfg)
        self._schedule_cursor_build()

    def _apply_size_debounced(self, new_sz: int):
        self._size_after_id = None
        self.cfg = save_config(self.cfg)
        self._refresh_cursor_preview_cache()
        if getattr(self, "_built_ani_px", 0) != new_sz:
            self._built_ani_px = new_sz
            self._schedule_cursor_build()
        else:
            threading.Thread(target=apply_cursor_size, args=(new_sz,), daemon=True).start()
            self._set_status(f"Resized cursor to {new_sz}px.", OK_COLOR)

    def _on_cursor_size_change(self, val: float):
        if self._syncing:
            return
        new_sz = max(24, min(192, int(round(val))))
        self.cfg["cursor_size"] = new_sz
        if getattr(self, "_size_after_id", None) is not None:
            self.after_cancel(self._size_after_id)
        self._size_after_id = self.after(120, lambda s=new_sz: self._apply_size_debounced(s))

    def _set_cursor_size(self, px: int):
        new_sz = max(24, min(192, int(px)))
        self.cfg["cursor_size"] = new_sz
        self.sl_cursor_size.set(new_sz, notify=False)
        if getattr(self, "_size_after_id", None) is not None:
            self.after_cancel(self._size_after_id)
        self._apply_size_debounced(new_sz)

    def _refresh_addon_buttons(self):
        is_standalone = is_standalone_shape_cfg(self.cfg)
        active_set = set() if is_standalone else set(self.cfg.get("addons") or [])
        for aid, btn in self.addon_btns.items():
            on = aid in active_set
            if is_standalone:
                btn.configure(
                    state="disabled",
                    bg=BG_ROOT,
                    fg=TEXT_MUTED,
                    highlightthickness=1,
                    highlightbackground=BORDER,
                    cursor="arrow",
                )
            else:
                btn.configure(
                    state="normal",
                    bg=ACCENT_DARK if on else BG_INPUT,
                    fg=ACCENT if on else TEXT_MUTED,
                    highlightthickness=1,
                    highlightbackground=ACCENT if on else BORDER,
                    cursor="hand2",
                )
        if hasattr(self, "addon_desc_lbl"):
            if is_standalone:
                self.addon_desc_lbl.configure(text="Add-ons are disabled for standalone custom-geometry themes.", fg=TEXT_MUTED)
            else:
                self.addon_desc_lbl.configure(text="Hover any add-on for details (1 active at a time).", fg=TEXT_MUTED)

    def _toggle_addon(self, addon_id: str):
        if self._syncing or is_standalone_shape_cfg(self.cfg) or addon_id not in VALID_ADDONS:
            return
        cur = list(self.cfg.get("addons") or [])
        self.cfg["addons"] = [] if addon_id in cur else [addon_id]
        if "chrono_pendulum" in self.cfg["addons"]:
            self._chrono_sched.reset(time.perf_counter())
            self._chrono_history.clear()
            self._last_chrono_mode = "normal"
        self._refresh_addon_buttons()
        self._refresh_cursor_preview_cache()
        self._on_cursor_appearance_edited()

    def _clear_addons(self):
        if not (self.cfg.get("addons") or []):
            return
        self.cfg["addons"] = []
        self._refresh_addon_buttons()
        self._refresh_cursor_preview_cache()
        self._on_cursor_appearance_edited()

    def _on_trail_style_change(self, val: str):
        if self._syncing:
            return
        if val == "dismantle_slash" and self.cfg.get("preset") != "crimson_katana":
            return
        if val == "prism_beam" and self.cfg.get("preset") != "cyber_prism":
            return
        if val == "hypercube_trail" and self.cfg.get("preset") not in ("tesseract_4d", "experimental_cube", "experimental_cube_v2", "experimental_cube_v3", "experimental_photo", "replica_cube"):
            return
        if val == "event_horizon_wake" and self.cfg.get("preset") != "black_hole":
            return
        self.cfg["trail_style"] = val
        self.seg_trail.set(val, notify=False, allow_none=True)
        self._refresh_dismantle_trail_exclusive_btn()
        if val == "none":
            self.trail_pts.clear()
        self._schedule_live_save()

    def _on_ripple_style_change(self, val: str):
        if self._syncing:
            return
        if val == "cleave_impact" and self.cfg.get("preset") != "crimson_katana":
            return
        if val == "prism_shatter" and self.cfg.get("preset") != "cyber_prism":
            return
        if val == "tesseract_collapse" and self.cfg.get("preset") not in ("tesseract_4d", "experimental_cube", "experimental_cube_v2", "experimental_cube_v3", "experimental_photo", "replica_cube"):
            return
        if val == "singularity_collapse" and self.cfg.get("preset") != "black_hole":
            return
        self.cfg["ripple_style"] = val
        self.seg_ripple.set(val, notify=False, allow_none=True)
        self._refresh_cleave_ripple_exclusive_btn()
        # Spawn a demo ripple in the preview box immediately so the user sees the new style right away!
        if val != "none":
            self.ripples.append((self.mouse_x, self.mouse_y, self.cfg["ripple_color"], time.perf_counter()))
        self._schedule_live_save()

    def _on_live_slider_change(self, _val):
        if self._syncing:
            return
        self.cfg["trail_length"] = round(float(self.sl_trail_len.get()), 2)
        self.cfg["trail_opacity"] = round(float(self.sl_trail_op.get()), 2)
        self.cfg["ripple_size"] = int(round(self.sl_ripple_size.get()))
        self.cfg["ripple_duration"] = round(float(self.sl_ripple_dur.get()), 2)
        self.cfg["ripple_opacity"] = round(float(self.sl_ripple_op.get()), 2)
        self._schedule_live_save()

    def _on_sound_toggle(self):
        if self._syncing:
            return
        self.cfg["sound_enabled"] = bool(self.var_sound.get())
        self._schedule_live_save()

    def _toggle_bgm_quick(self):
        on = not bool(self.cfg.get("bgm_enabled", True))
        self.cfg["bgm_enabled"] = on
        self.var_bgm.set(on)
        self._refresh_bgm_button()
        if on:
            self._update_bgm_playback(regenerate=False)
            self._set_status("Background music resumed.", OK_COLOR)
        else:
            self._stop_bgm_now()
            self._set_status("Background music muted.", TEXT_MUTED)
        self.cfg = save_config(self.cfg)

    def _on_bgm_change(self):
        if self._syncing:
            return
        self.cfg["bgm_enabled"] = bool(self.var_bgm.get())
        self._refresh_bgm_button()
        self._update_bgm_playback(regenerate=False)
        self._schedule_live_save()

    def _on_bgm_vol_change(self, _val):
        if self._syncing:
            return
        self.cfg["bgm_volume"] = round(float(self.sl_bgm_vol.get()), 2)
        self._schedule_live_save()
        if self._bgm_regen_after_id is not None:
            self.after_cancel(self._bgm_regen_after_id)
        self._bgm_regen_after_id = self.after(220, lambda: self._update_bgm_playback(regenerate=True))

    def _is_studio_foreground(self) -> bool:
        if self._closed:
            return False
        try:
            if self.state() != "normal" and self.state() != "zoomed":
                return False
            fg = ctypes.windll.user32.GetForegroundWindow()
            if not fg:
                return False
            pid = ctypes.c_ulong(0)
            ctypes.windll.user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
            return pid.value == os.getpid()
        except Exception:
            return False

    def _on_unmap(self, event):
        if event.widget is self:
            self._stop_bgm_now()

    def _stop_bgm_now(self):
        if self._bgm_playing:
            stop_bgm()
            self._bgm_playing = False
        else:
            stop_bgm()

    def _check_bgm_focus(self):
        if self._closed:
            self._stop_bgm_now()
            return
        if not self.cfg.get("bgm_enabled", True):
            self._stop_bgm_now()
            return
        if self._is_studio_foreground():
            if not self._bgm_playing:
                self._update_bgm_playback(regenerate=False)
        else:
            self._stop_bgm_now()

    def _update_bgm_playback(self, regenerate: bool = False):
        if self._closed:
            self._stop_bgm_now()
            return
        try:
            if not self.cfg.get("bgm_enabled", True):
                self._stop_bgm_now()
                return
            if regenerate or not os.path.exists(BGM_WAV_PATH):
                self._stop_bgm_now()
                generate_bgm_wav(BGM_WAV_PATH, float(self.cfg.get("bgm_volume", 0.45)))
            if not self._is_studio_foreground():
                self._stop_bgm_now()
                return
            winsound.PlaySound(BGM_WAV_PATH, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
            self._bgm_playing = True
        except Exception:
            self._bgm_playing = False

    def _schedule_live_save(self):
        if self._live_save_after_id is not None:
            self.after_cancel(self._live_save_after_id)
        self._live_save_after_id = self.after(100, self._apply_live)

    def _schedule_cursor_build(self):
        if self._cursor_build_after_id is not None:
            self.after_cancel(self._cursor_build_after_id)
        self._start_apply_progress()
        self._cursor_build_after_id = self.after(120, self._trigger_cursor_build)

    def _draw_apply_progress(self):
        if self._closed or not hasattr(self, "apply_prog_canvas"):
            return
        c = self.apply_prog_canvas
        w = max(1, c.winfo_width())
        h = max(1, c.winfo_height())
        c.delete("all")
        fill_w = int(round(w * max(0.0, min(1.0, self._apply_prog_val))))
        if fill_w > 0:
            c.create_rectangle(0, 0, fill_w, h, fill=self._apply_prog_color, outline="")

    def _get_apply_mode_key(self, cfg: dict) -> str:
        if cfg.get("border_style") == "dismantle":
            return "dismantle"
        if cfg.get("border_style") in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "experimental_photo", "replica_mirror", "event_horizon"):
            return "hypercube_4d"
        if cfg.get("preset") == "celestial_nebula" and cfg.get("outside_effect") == "celestial_cosmos":
            return "celestial"
        return "standard"

    def _load_apply_timings(self) -> dict[str, list[float]]:
        defaults = {
            "dismantle": [15.0, 10.0],
            "hypercube_4d": [3.8, 5.5],
            "celestial": [11.0, 9.0],
            "standard": [4.5, 6.5],
        }
        tpath = os.path.join(BASE_DIR, "apply_timings.json")
        try:
            import json
            if os.path.exists(tpath):
                raw = json.load(open(tpath, "r", encoding="utf-8"))
                for k, v in defaults.items():
                    if isinstance(raw.get(k), list) and len(raw[k]) == 2:
                        defaults[k] = [max(0.5, min(120.0, float(raw[k][0]))), max(0.5, min(120.0, float(raw[k][1])))]
        except Exception:
            pass
        return defaults

    def _save_apply_timings(self):
        tpath = os.path.join(BASE_DIR, "apply_timings.json")
        try:
            import json
            with open(tpath, "w", encoding="utf-8") as f:
                json.dump(self._est_timings, f, indent=2)
        except Exception:
            pass

    def _start_apply_progress(self):
        if self._apply_prog_after_id is not None:
            self.after_cancel(self._apply_prog_after_id)
            self._apply_prog_after_id = None
        self._active_prog_mode = self._get_apply_mode_key(self.cfg)
        p1, p2 = self._est_timings[self._active_prog_mode]
        sz_mult = 1.35 if int(self.cfg.get("cursor_size", 32)) > 64 else 1.0
        self._est_phase1_sec = p1 * sz_mult
        self._est_phase2_sec = p2 * sz_mult
        self._apply_prog_phase = 1
        self._apply_prog_val = 0.04
        self._apply_prog_start_t = time.perf_counter()
        self._apply_prog_p2_t = 0.0
        self._prog_done = 0
        self._prog_total = 0
        self._apply_prog_color = ACCENT
        self._set_status("Applying pointer live to Windows...", ACCENT)
        self._draw_apply_progress()
        self._apply_prog_after_id = self.after(50, self._tick_apply_progress)

    def _set_apply_progress_phase(self, phase: int):
        if self._closed or self._apply_prog_phase == 0:
            return
        self._apply_prog_phase = phase
        if phase == 2:
            self._apply_prog_p2_t = time.perf_counter()
            self._prog_done = 0
            self._prog_total = 0
            self._apply_prog_val = max(self._apply_prog_val, 0.45)
            self._apply_prog_color = ACCENT
            self._draw_apply_progress()

    def _set_apply_frame_progress(self, phase: int, done: int, total: int):
        if self._closed or self._apply_prog_phase != phase:
            return
        self._prog_done = done
        self._prog_total = total

    def _finish_apply_progress(self, ok: bool, p1_dur: float = 0.0, p2_dur: float = 0.0, mode_key: str | None = None):
        if self._apply_prog_after_id is not None:
            self.after_cancel(self._apply_prog_after_id)
            self._apply_prog_after_id = None
        self._apply_prog_phase = 0
        if ok:
            mkey = mode_key or self._active_prog_mode
            if mkey in self._est_timings:
                old_p1, old_p2 = self._est_timings[mkey]
                if 0.1 <= p1_dur <= 120.0:
                    old_p1 = 0.55 * old_p1 + 0.45 * p1_dur
                if 0.1 <= p2_dur <= 120.0:
                    old_p2 = 0.55 * old_p2 + 0.45 * p2_dur
                self._est_timings[mkey] = [old_p1, old_p2]
                self._save_apply_timings()
            self._apply_prog_val = 1.0
            self._apply_prog_color = OK_COLOR
        else:
            self._apply_prog_val = 1.0
            self._apply_prog_color = ERR_COLOR
        self._draw_apply_progress()

    def _tick_apply_progress(self):
        self._apply_prog_after_id = None
        if self._closed or self._apply_prog_phase == 0:
            return
        now = time.perf_counter()
        done = getattr(self, "_prog_done", 0)
        total = getattr(self, "_prog_total", 0)
        if self._apply_prog_phase == 1:
            elapsed = max(0.0, now - self._apply_prog_start_t)
            if total > 0 and done >= 3:
                frac = min(1.0, done / total)
                self._apply_prog_val = max(self._apply_prog_val, 0.04 + 0.41 * frac)
                rem1 = max(0.0, (elapsed / done) * (total - done))
                self._set_status(f"Updating pointer ({done}/{total} frames, ~{rem1:.1f}s)...", ACCENT)
            else:
                est1 = max(0.5, self._est_phase1_sec + 0.12)
                self._apply_prog_val = 0.04 + 0.18 * (1.0 - math.exp(-2.2 * elapsed / est1))
                self._set_status("Updating pointer...", ACCENT)
        elif self._apply_prog_phase == 2:
            elapsed2 = max(0.0, now - self._apply_prog_p2_t)
            if total > 0 and done >= 6:
                frac2 = min(1.0, done / total)
                self._apply_prog_val = max(self._apply_prog_val, 0.45 + 0.53 * frac2)
                rem2 = max(0.0, (elapsed2 / done) * (total - done))
                self._set_status(f"Pointer live! Finishing secondary cursors ({done}/{total}, ~{rem2:.1f}s)...", OK_COLOR)
            else:
                est2 = max(0.5, self._est_phase2_sec)
                self._apply_prog_val = max(self._apply_prog_val, 0.45 + 0.18 * (1.0 - math.exp(-2.2 * elapsed2 / est2)))
                self._set_status("Pointer live! Finishing secondary cursors...", OK_COLOR)
        self._draw_apply_progress()
        self._apply_prog_after_id = self.after(50, self._tick_apply_progress)

    def _set_status(self, msg: str, color: str = TEXT_MUTED):
        self.status_lbl.configure(text=msg, fg=color)

    def _ensure_trail_running(self, force_restart: bool = False):
        def _spawn():
            pid_path = os.path.join(BASE_DIR, "trail.pid")
            running = False
            if os.path.exists(pid_path):
                try:
                    pid = int(open(pid_path, "r", encoding="utf-8").read().strip())
                    if force_restart:
                        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, creationflags=0x08000000)
                        running = False
                    else:
                        res = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, creationflags=0x08000000)
                        running = str(pid) in res.stdout
                except Exception:
                    running = False
            if not running:
                pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
                if not os.path.exists(pyw):
                    pyw = r"C:\Users\zhiyu\miniconda3\pythonw.exe"
                subprocess.Popen([pyw, os.path.join(BASE_DIR, "cursor_trail.pyw")], creationflags=0x00000008)

        threading.Thread(target=_spawn, daemon=True).start()

    def _apply_live(self):
        self._live_save_after_id = None
        self.cfg = save_config(self.cfg)
        self._ensure_trail_running(force_restart=False)
        if not self._building:
            self._set_status("Trail, click ripple & audio synced.", OK_COLOR)

    def _make_new_default(self):
        self.cfg = save_config(self.cfg)
        save_user_default(self.cfg)
        self._set_status("Saved current setup as default.", OK_COLOR)

    def _reset_defaults(self):
        self.cfg = save_config(load_user_default())
        self._sync_ui_from_cfg()
        self._refresh_cursor_preview_cache()
        self._update_bgm_playback(regenerate=True)
        self._ensure_trail_running(force_restart=False)
        self._trigger_cursor_build()
        self._set_status("Restored default setup.", OK_COLOR)

    def _export_showcase_gif(self, transparent: bool = False):
        if self._exporting_gif:
            return
        self._exporting_gif = True
        cfg_snap = dict(self.cfg)
        preset = str(cfg_snap.get("preset") or "custom")
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", preset) or "custom"
        label = PRESETS.get(preset, {}).get("label", "Custom Cursor")
        kind_tag = "transparent" if transparent else "showcase"
        mode_label = self.export_mode_var.get()
        export_mode = dict(GIF_EXPORT_MODES).get(mode_label, "arrow")
        mode_tag = "" if export_mode == "arrow" else f"_{export_mode}"
        downloads_dir = os.path.join(os.path.expanduser("~"), "Downloads")
        os.makedirs(downloads_dir, exist_ok=True)
        out_name = f"{safe_name}{mode_tag}_{kind_tag}.gif"
        out_path = os.path.join(downloads_dir, out_name)

        self.btn_export_dark_gif.configure(state="disabled")
        self.btn_export_trans_gif.configure(state="disabled")
        self._set_status(f"Exporting {label} [{mode_label}] {kind_tag} GIF to Downloads...", ACCENT)

        def worker():
            try:
                bstyle = cfg_snap.get("border_style", "classic")
                if export_mode not in ("arrow", "hand", "help"):
                    n_frames, dur_ms = 60, 33   # 2.0s loop @ 30 FPS for non-pointer cursor types
                elif bstyle == "dismantle":
                    n_frames, dur_ms = 200, 50  # Full 10.0s loop @ 20 FPS (clean Discord file size!)
                elif (
                    (preset == "celestial_nebula" and cfg_snap.get("outside_effect") == "celestial_cosmos")
                    or bstyle in ("prism_refract", "hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "replica_mirror", "event_horizon")
                ):
                    n_frames, dur_ms = 120, 33  # Full 4.0s loop @ 30 FPS
                else:
                    n_frames, dur_ms = 60, 33   # Full 2.0s loop @ 30 FPS

                eff_kind = cfg_snap.get("outside_effect", "none") if export_mode in ("arrow", "hand", "help") else "none"
                render_sz = 192 if transparent else 200
                _get_static_geo(render_sz, export_mode, eff_kind)
                workers = min(8, max(2, os.cpu_count() or 4))

                if transparent:
                    def _r_trans(idx: int) -> Image.Image:
                        return render_violent_prism_frame(render_sz, idx, n_frames, mode=export_mode, cfg=cfg_snap)

                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        frames = list(ex.map(_r_trans, range(n_frames)))
                    save_transparent_gif(frames, out_path, duration_ms=dur_ms)
                else:
                    # Crisp 260x260 dark showcase card with subtle border + theme badge header
                    card_w, card_h = 260, 260
                    accent_rgb = hex_to_rgb_tuple(cfg_snap.get("secondary_color", "#00ebff"))
                    base_card = Image.new("RGB", (card_w, card_h), (10, 12, 20))
                    cd = ImageDraw.Draw(base_card)
                    cd.rectangle([2, 2, card_w - 3, card_h - 3], outline=accent_rgb, width=1)
                    header_title = label.upper() if export_mode == "arrow" else f"{label.upper()} • {export_mode.upper()}"
                    cd.text((12, 10), header_title, fill=accent_rgb)
                    cd.text((card_w - 64, 10), f"{n_frames * dur_ms / 1000.0:.1f}s LOOP", fill=(140, 160, 195))

                    _gif_dither = Image.Dither.FLOYDSTEINBERG if bstyle in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "experimental_photo", "replica_mirror", "event_horizon") else Image.Dither.NONE

                    def _r_dark(idx: int) -> Image.Image:
                        im = render_violent_prism_frame(render_sz, idx, n_frames, mode=export_mode, cfg=cfg_snap)
                        card = base_card.copy()
                        card.paste(im, ((card_w - render_sz) // 2, 38), im)
                        return card.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=_gif_dither)

                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        frames = list(ex.map(_r_dark, range(n_frames)))
                    frames[0].save(
                        out_path,
                        save_all=True,
                        append_images=frames[1:],
                        duration=dur_ms,
                        loop=0,
                        optimize=True,
                    )

                size_kb = os.path.getsize(out_path) / 1024.0
                self.after(0, lambda: self._set_status(f"Exported {out_name} ({size_kb:.0f} KB) to Downloads.", OK_COLOR))
            except Exception as exc:
                try:
                    import traceback
                    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gif_export_error.log"), "a", encoding="utf-8") as _lf:
                        _lf.write(f"[{export_mode}] {traceback.format_exc()}\n")
                except Exception:
                    pass
                err_msg = f"GIF export failed ({export_mode}): {exc}"
                self.after(0, lambda m=err_msg: self._set_status(m, ERR_COLOR))
            finally:
                def _unlock():
                    self._exporting_gif = False
                    if not self._closed:
                        self.btn_export_dark_gif.configure(state="normal")
                        self.btn_export_trans_gif.configure(state="normal")
                self.after(0, _unlock)

        threading.Thread(target=worker, daemon=True).start()

    def _trigger_cursor_build(self):
        self._cursor_build_after_id = None
        cfg_snap = dict(self.cfg)
        with self._build_lock:
            self._pending_cfg = cfg_snap
            if self._building:
                return
            self._building = True

        if self._apply_prog_phase == 0:
            self._start_apply_progress()

        def worker():
            while True:
                with self._build_lock:
                    cur_cfg = self._pending_cfg
                    self._pending_cfg = None
                if cur_cfg is None:
                    with self._build_lock:
                        self._building = False
                    break
                try:
                    t0 = time.perf_counter()
                    # Phase 1: Instant primary pointer (arrow + hand) -> apply IMMEDIATELY!
                    build_primary_pointers(
                        cur_cfg,
                        progress_cb=lambda d, tot: self.after(0, lambda dd=d, tt=tot: self._set_apply_frame_progress(1, dd, tt)),
                    )
                    apply_custom(primary_only=True)
                    sz_val = int(cur_cfg.get("cursor_size", 32))
                    if sz_val != getattr(self, "_last_applied_cursor_size", None):
                        apply_cursor_size(sz_val)
                        self._last_applied_cursor_size = sz_val
                    t1 = time.perf_counter()

                    with self._build_lock:
                        if self._pending_cfg is not None:
                            continue

                    self.after(0, lambda: self._set_apply_progress_phase(2))

                    # Phase 2: Secondary cursors (ibeam, busy, resize, etc.)
                    build_secondary_cursors(
                        cur_cfg,
                        progress_cb=lambda d, tot: self.after(0, lambda dd=d, tt=tot: self._set_apply_frame_progress(2, dd, tt)),
                    )
                    apply_custom()
                    t2 = time.perf_counter()

                    with self._build_lock:
                        if self._pending_cfg is not None:
                            continue
                        need_chrono = ("chrono_pendulum" in (cur_cfg.get("addons") or []))
                        if not need_chrono:
                            self._building = False
                    p1_dur, p2_dur = t1 - t0, t2 - t1
                    mkey = self._get_apply_mode_key(cur_cfg)
                    self.after(0, lambda d1=p1_dur, d2=p2_dur, mk=mkey: (
                        self._finish_apply_progress(True, d1, d2, mk),
                        self._set_status("Active on Windows — all changes sync automatically.", OK_COLOR),
                    ))

                    if need_chrono:
                        def _chrono_cancelled():
                            with self._build_lock:
                                return self._pending_cfg is not None
                        build_chrono_anomaly_arrows(cur_cfg, cancel_cb=_chrono_cancelled)
                        with self._build_lock:
                            if self._pending_cfg is not None:
                                continue
                            self._building = False
                    break
                except Exception as exc:
                    with self._build_lock:
                        self._building = False
                        self._pending_cfg = None
                    msg = f"Error: {exc}"
                    self.after(0, lambda m=msg: (
                        self._finish_apply_progress(False),
                        self._set_status(m, ERR_COLOR),
                    ))
                    break

        threading.Thread(target=worker, daemon=True).start()

    def _on_canvas_move(self, event):
        self.mouse_x = float(event.x)
        self.mouse_y = float(event.y)
        now = time.perf_counter()
        if "chrono_pendulum" in (self.cfg.get("addons") or []):
            if not self._chrono_history or math.hypot(self.mouse_x - self._chrono_history[-1][0], self.mouse_y - self._chrono_history[-1][1]) >= 3.0:
                self._chrono_history.append([self.mouse_x, self.mouse_y, now])
            self._chrono_history = [p for p in self._chrono_history if now - p[2] <= 2.6]
        if self.cfg["trail_style"] != "none":
            if not self.trail_pts or math.hypot(self.mouse_x - self.trail_pts[-1][0], self.mouse_y - self.trail_pts[-1][1]) >= 3.0:
                self.trail_pts.append((self.mouse_x, self.mouse_y, now))
                if len(self.trail_pts) > 22:
                    self.trail_pts = self.trail_pts[-22:]

    def _on_canvas_click(self, event, right: bool = False):
        if self.cfg["ripple_style"] != "none":
            col = self.cfg["ripple_right_color"] if right else self.cfg["ripple_color"]
            self.ripples.append((float(event.x), float(event.y), col, time.perf_counter(), bool(right)))

    def _get_bg_image(self, w: int, h: int) -> Image.Image:
        if self._bg_cache_img is not None and self._bg_cache_size == (w, h):
            return self._bg_cache_img

        bg = Image.new("RGBA", (w, h), (11, 16, 29, 255))
        draw = ImageDraw.Draw(bg)
        mid = w // 2
        draw.rectangle([mid, 0, w, h], fill=(242, 246, 252, 255))

        # Subtle cyber grid lines so transparency & glow depth are easy to judge
        for gx in range(24, mid, 28):
            draw.line([(gx, 0), (gx, h)], fill=(19, 29, 51, 255), width=1)
        for gx in range(mid + 24, w, 28):
            draw.line([(gx, 0), (gx, h)], fill=(226, 233, 245, 255), width=1)
        for gy in range(24, h, 28):
            draw.line([(0, gy), (mid, gy)], fill=(19, 29, 51, 255), width=1)
            draw.line([(mid, gy), (w, gy)], fill=(226, 233, 245, 255), width=1)

        # Clean pill badges well inside the frame (never cut off!)
        draw.rounded_rectangle([10, h - 28, 66, h - 10], radius=5, fill=(18, 28, 48, 230))
        draw.text((21, h - 25), "DARK", fill=(130, 158, 196, 255))
        draw.rounded_rectangle([w - 70, h - 28, w - 10, h - 10], radius=5, fill=(218, 227, 242, 230))
        draw.text((w - 57, h - 25), "LIGHT", fill=(78, 96, 124, 255))

        self._bg_cache_size = (w, h)
        self._bg_cache_img = bg
        return bg

    def _animate_preview(self):
        if self._closed:
            return
        t0 = time.perf_counter()
        try:
            pending = self._ready_preview
            if pending is not None:
                self._ready_preview = None
                p_tok, p_frames, p_seq = pending
                if p_tok == self._preview_gen_token and not self._closed:
                    if len(p_frames) <= 30:
                        self._preview_frames = p_frames
                        self._preview_tk_frames = [ImageTk.PhotoImage(im) for im in p_frames]
                        self._preview_seq = p_seq
                        self._last_cur_idx = -1
                        self._pending_tk_queue = None
                    else:
                        # Incrementally convert large sprite buffers (16 frames/tick) to avoid main-thread frame drops
                        self._pending_tk_queue = [p_tok, p_frames, p_seq, []]

            q = self._pending_tk_queue
            if q is not None:
                q_tok, q_frames, q_seq, built = q
                if q_tok != self._preview_gen_token or self._closed:
                    self._pending_tk_queue = None
                else:
                    end_i = min(len(q_frames), len(built) + 16)
                    for k in range(len(built), end_i):
                        built.append(ImageTk.PhotoImage(q_frames[k]))
                    if len(built) >= len(q_frames):
                        self._preview_frames = q_frames
                        self._preview_tk_frames = built
                        self._preview_seq = q_seq
                        self._last_cur_idx = -1
                        self._pending_tk_queue = None

            c_pending = self._ready_chrono_previews
            if c_pending is not None:
                self._ready_chrono_previews = None
                c_tok, c_map = c_pending
                if c_tok == self._preview_gen_token and not self._closed:
                    self._chrono_preview_tk = {
                        cm: [ImageTk.PhotoImage(im) for im in imgs]
                        for cm, imgs in c_map.items()
                    }
                    self._last_sprite_key = None

            self._animate_preview_step()
        except Exception:
            pass
        finally:
            if not self._closed:
                spent_ms = int((time.perf_counter() - t0) * 1000.0)
                delay = max(1, 16 - spent_ms)
                self._anim_after_id = self.after(delay, self._animate_preview)

    def _animate_preview_step(self):
        w = max(300, self.canvas.winfo_width())
        h = max(220, self.canvas.winfo_height())
        now = time.perf_counter()
        dt = max(0.0, min(0.05, now - self._last_anim_t))
        self._last_anim_t = now

        # Watchdog: ensure BGM never plays while minimized, unfocused, or closed
        if now - self._last_focus_poll >= 0.35:
            self._last_focus_poll = now
            self._check_bgm_focus()

        # Chronoweave scheduler: 3 independent random 20-30s time anomalies (rewind / overdrive / dilate)
        active_addons = [] if is_standalone_shape_cfg(self.cfg) else [a for a in (self.cfg.get("addons") or []) if a and a != "none"]
        chrono_on = ("chrono_pendulum" in active_addons)
        chrono_mode, chrono_prog, speed_mult = "normal", 0.0, 1.0
        if chrono_on:
            chrono_mode, _changed, chrono_prog = self._chrono_sched.update(now)
            if chrono_mode != self._last_chrono_mode:
                self._last_chrono_mode = chrono_mode
                if chrono_mode == "rewind":
                    self._set_status("Chronoweave anomaly: Temporal Rewind triggered!", WARN_COLOR)
                elif chrono_mode == "overdrive":
                    self._set_status("Chronoweave anomaly: Overdrive (3.5x) triggered!", ACCENT)
                elif chrono_mode == "dilate":
                    self._set_status("Chronoweave anomaly: Time Dilation (0.2x) triggered!", ACCENT)
                elif not self._building:
                    self._set_status("Active on Windows — all changes sync automatically.", OK_COLOR)
            if chrono_mode == "rewind":
                speed_mult = -2.4
            elif chrono_mode == "overdrive":
                speed_mult = 3.5
            elif chrono_mode == "dilate":
                speed_mult = 0.22

        # 0. Persistent cached background layer (only rebuilt on window resize!)
        if self._bg_cache_size != (w, h) or self._bg_item_id is None:
            bg = self._get_bg_image(w, h)
            self._bg_tk_img = ImageTk.PhotoImage(bg.convert("RGB"))
            if self._bg_item_id is None:
                self._bg_item_id = self.canvas.create_image(0, 0, anchor="nw", image=self._bg_tk_img)
            else:
                self.canvas.itemconfigure(self._bg_item_id, image=self._bg_tk_img)

        # 1-2. Trail & Click Ripples overlay (ONLY allocated when trails/ripples/anomaly FX are active!)
        max_age = float(self.cfg["trail_length"])
        t_op = float(self.cfg["trail_opacity"])
        self.trail_pts = [p for p in self.trail_pts if now - p[2] <= max_age]
        t_style = self.cfg["trail_style"]

        r_dur = float(self.cfg["ripple_duration"])
        r_max = float(self.cfg["ripple_size"])
        r_op = float(self.cfg["ripple_opacity"])
        self.ripples = [r for r in self.ripples if now - r[3] <= r_dur]
        r_style = self.cfg["ripple_style"]

        has_trail = (t_style != "none" and len(self.trail_pts) >= 2)
        has_ripples = (r_style != "none" and len(self.ripples) > 0)
        has_chrono_fx = (chrono_on and chrono_mode != "normal")
        if has_trail or has_ripples or has_chrono_fx:
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)

            class _PilAdapter:
                def line(self, x0, y0, x1, y1, r, g, b, a, width=1.5):
                    if a >= 4:
                        od.line([(x0, y0), (x1, y1)], fill=(r, g, b, a), width=max(1, int(round(width))))
                def circle(self, cx, cy, rad, r, g, b, a, fill=True, width=1.5):
                    if a >= 4 and rad > 0.2:
                        box = [cx - rad, cy - rad, cx + rad, cy + rad]
                        if fill:
                            od.ellipse(box, fill=(r, g, b, a))
                        else:
                            od.ellipse(box, outline=(r, g, b, a), width=max(1, int(round(width))))
                def rect(self, x, y, rw, rh, r, g, b, a):
                    if a >= 4 and rw > 0 and rh > 0:
                        od.rectangle([x, y, x + rw, y + rh], fill=(r, g, b, a))
                def poly(self, pts, r, g, b, a):
                    if a >= 4 and len(pts) >= 3:
                        od.polygon([(float(px), float(py)) for px, py in pts], fill=(r, g, b, a))

            pil_adapter = _PilAdapter()
            if has_trail:
                draw_trail(pil_adapter, self.trail_pts, 0.0, 0.0, now, t_style, hex_to_rgb_tuple(self.cfg["trail_color"]), max_age, t_op)
            if has_ripples:
                for r_item in self.ripples:
                    rx, ry, rhex, born = r_item[0], r_item[1], r_item[2], r_item[3]
                    t = (now - born) / r_dur
                    if t < 1.0:
                        draw_ripple(pil_adapter, rx, ry, t, r_style, hex_to_rgb_tuple(rhex), r_max, r_op, seed_val=born)
            if active_addons:
                draw_addon_behavior_fx(
                    pil_adapter,
                    self.trail_pts if has_trail else [],
                    self.ripples if has_ripples else [],
                    0.0,
                    0.0,
                    now,
                    active_addons[0],
                    hex_to_rgb_tuple(self.cfg["primary_color"]),
                    hex_to_rgb_tuple(self.cfg["secondary_color"]),
                    hex_to_rgb_tuple(self.cfg["core_color"]),
                    opacity=min(t_op, 0.95),
                    chrono_mode=chrono_mode,
                    chrono_progress=chrono_prog,
                    cursor_pos=(self.mouse_x, self.mouse_y),
                    chrono_history=self._chrono_history,
                    ripple_dur=r_dur,
                    ripple_size=r_max,
                )

            self._tk_ov_img = ImageTk.PhotoImage(overlay)
            if self._ov_item_id is None:
                self._ov_item_id = self.canvas.create_image(0, 0, anchor="nw", image=self._tk_ov_img)
                if self._cur_item_id is not None:
                    self.canvas.tag_raise(self._cur_item_id)
            else:
                self.canvas.itemconfigure(self._ov_item_id, image=self._tk_ov_img, state="normal")
        elif self._ov_item_id is not None:
            self.canvas.itemconfigure(self._ov_item_id, state="hidden")

        # 3. Direct native-pixel Tk sprite blit using continuous phase accumulator (zero teleport on speed changes!)
        if self._preview_tk_frames:
            fps = getattr(self, "_preview_fps", 30.0)
            use_var = chrono_on and chrono_mode != "normal" and bool(self._chrono_preview_tk.get(chrono_mode))
            if use_var:
                frames_src = self._chrono_preview_tk[chrono_mode]
                v_fps = {"rewind": 28.0, "overdrive": 42.0, "dilate": 6.5}.get(chrono_mode, fps)
                self._preview_step_pos = (self._preview_step_pos + dt * v_fps) % max(1, len(frames_src))
                f_idx = int(self._preview_step_pos) % len(frames_src)
                sp_key = (chrono_mode, f_idx)
            else:
                frames_src = self._preview_tk_frames
                seq_len = len(self._preview_seq) if self._preview_seq is not None else len(frames_src)
                self._preview_step_pos = (self._preview_step_pos + dt * fps * speed_mult) % max(1, seq_len)
                step_i = int(self._preview_step_pos) % max(1, seq_len)
                f_idx = self._preview_seq[step_i] if self._preview_seq is not None else (step_i % len(frames_src))
                if f_idx >= len(frames_src):
                    f_idx = 0
                sp_key = ("normal", f_idx)

            hx, hy = self._preview_hotspot
            px = int(round(self.mouse_x)) - hx
            py = int(round(self.mouse_y)) - hy
            if self._cur_item_id is None:
                self._cur_item_id = self.canvas.create_image(px, py, anchor="nw", image=frames_src[f_idx])
                self._last_cur_idx = f_idx
                self._last_sprite_key = sp_key
                self._last_cur_pos = (px, py)
            else:
                if sp_key != self._last_sprite_key:
                    self.canvas.itemconfigure(self._cur_item_id, image=frames_src[f_idx])
                    self._last_cur_idx = f_idx
                    self._last_sprite_key = sp_key
                if (px, py) != self._last_cur_pos:
                    self.canvas.coords(self._cur_item_id, px, py)
                    self._last_cur_pos = (px, py)

    def _on_close(self):
        self._closed = True
        for aid in (self._anim_after_id, self._live_save_after_id, self._cursor_build_after_id, self._bgm_regen_after_id):
            if aid is not None:
                try:
                    self.after_cancel(aid)
                except Exception:
                    pass
        self._stop_bgm_now()
        try:
            ctypes.windll.winmm.timeEndPeriod(1)
        except Exception:
            pass
        try:
            if os.path.exists(STUDIO_PID_PATH):
                os.remove(STUDIO_PID_PATH)
        except OSError:
            pass
        try:
            self.quit()
            self.destroy()
        except Exception:
            pass


def _stop_previous_studio():
    if os.path.exists(STUDIO_PID_PATH):
        try:
            old_pid = int(open(STUDIO_PID_PATH, "r", encoding="utf-8").read().strip())
            if old_pid != os.getpid():
                subprocess.run(["taskkill", "/PID", str(old_pid), "/F"], capture_output=True, creationflags=0x08000000)
        except Exception:
            pass
    with open(STUDIO_PID_PATH, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))


if __name__ == "__main__":
    _stop_previous_studio()
    atexit.register(stop_bgm)
    app = CursorStudioApp()
    try:
        app.mainloop()
    finally:
        stop_bgm()
        try:
            ctypes.windll.winmm.timeEndPeriod(1)
        except Exception:
            pass
        try:
            if os.path.exists(STUDIO_PID_PATH):
                os.remove(STUDIO_PID_PATH)
        except OSError:
            pass
        os._exit(0)
