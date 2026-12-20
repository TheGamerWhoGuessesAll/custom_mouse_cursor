import os
import sys
import io
import time
import math
import wave
import struct
import subprocess
import random
import threading
import winsound
import ctypes
from ctypes import wintypes
from cursor_config import CONFIG_PATH, load_config, hex_to_rgb_tuple
from apply_cursor import apply_chrono_variant
from trail_effects import draw_trail
from ripple_effects import draw_ripple
from addon_fx import ChronoweaveScheduler, draw_addon_behavior_fx

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PID_PATH = os.path.join(BASE_DIR, "trail.pid")
LOG_PATH = os.path.join(BASE_DIR, "trail.log")

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
gdiplus = ctypes.WinDLL("gdiplus", use_last_error=True)

WS_POPUP = 0x80000000
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
DIB_RGB_COLORS = 0
SW_SHOWNOACTIVATE = 4
HWND_TOPMOST = -1
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
PM_REMOVE = 0x0001

WNDPROC = ctypes.WINFUNCTYPE(
    ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HICON),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class POINTF(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hCursor", wintypes.HANDLE),
        ("ptScreenPos", POINT),
    ]


CURSOR_SHOWING = 0x00000001


class SIZE(ctypes.Structure):
    _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


class GdiplusStartupInput(ctypes.Structure):
    _fields_ = [
        ("GdiplusVersion", wintypes.UINT),
        ("DebugEventCallback", ctypes.c_void_p),
        ("SuppressBackgroundThread", wintypes.BOOL),
        ("SuppressExternalCodecs", wintypes.BOOL),
    ]


# Explicit 64-bit Win32 signatures
user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.DefWindowProcW.restype = ctypes.c_ssize_t
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.RegisterClassExW.restype = wintypes.ATOM
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
]
user32.CreateWindowExW.restype = wintypes.HWND
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.ShowWindow.restype = wintypes.BOOL
user32.IsWindow.argtypes = [wintypes.HWND]
user32.IsWindow.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.SetWindowPos.argtypes = [
    wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT
]
user32.SetWindowPos.restype = wintypes.BOOL
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.ReleaseDC.restype = ctypes.c_int
user32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
user32.GetCursorPos.restype = wintypes.BOOL
user32.GetCursorInfo.argtypes = [ctypes.POINTER(CURSORINFO)]
user32.GetCursorInfo.restype = wintypes.BOOL
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
user32.PeekMessageW.restype = wintypes.BOOL
user32.UpdateLayeredWindow.argtypes = [
    wintypes.HWND, wintypes.HDC, ctypes.POINTER(POINT), ctypes.POINTER(SIZE),
    wintypes.HDC, ctypes.POINTER(POINT), wintypes.COLORREF, ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD,
]
user32.UpdateLayeredWindow.restype = wintypes.BOOL

gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.CreateDIBSection.argtypes = [
    wintypes.HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP

kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HINSTANCE

# GDI+ signatures
gdiplus.GdiplusStartup.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(GdiplusStartupInput), ctypes.c_void_p]
gdiplus.GdiplusStartup.restype = ctypes.c_int
gdiplus.GdiplusShutdown.argtypes = [ctypes.c_ulonglong]
gdiplus.GdipCreateFromHDC.argtypes = [wintypes.HDC, ctypes.POINTER(ctypes.c_void_p)]
gdiplus.GdipCreateFromHDC.restype = ctypes.c_int
gdiplus.GdipDeleteGraphics.argtypes = [ctypes.c_void_p]
gdiplus.GdipSetSmoothingMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
gdiplus.GdipCreatePen1.argtypes = [wintypes.DWORD, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
gdiplus.GdipSetPenDashStyle.argtypes = [ctypes.c_void_p, ctypes.c_int]
gdiplus.GdipDeletePen.argtypes = [ctypes.c_void_p]
gdiplus.GdipDrawLine.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
gdiplus.GdipDrawEllipse.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
gdiplus.GdipCreateSolidFill.argtypes = [wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
gdiplus.GdipDeleteBrush.argtypes = [ctypes.c_void_p]
gdiplus.GdipFillEllipse.argtypes = [wintypes.HDC if False else ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
gdiplus.GdipFillRectangle.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
gdiplus.GdipFillPolygon.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]


@WNDPROC
def wnd_proc(hwnd, msg, wparam, lparam):
    if msg == 0x0010:
        user32.DestroyWindow(hwnd)
        return 0
    if msg == 0x0002:
        user32.PostQuitMessage(0)
        return 0
    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)


def create_overlay_window():
    hinst = kernel32.GetModuleHandleW(None)
    cls_name = "CyberPrismNeuralTrailOverlay"
    wc = WNDCLASSEXW()
    wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
    wc.lpfnWndProc = wnd_proc
    wc.hInstance = hinst
    wc.lpszClassName = cls_name
    user32.RegisterClassExW(ctypes.byref(wc))

    ex_style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    hwnd = user32.CreateWindowExW(
        ex_style, cls_name, "CyberPrismNeuralTrail", WS_POPUP,
        0, 0, 16, 16, None, None, hinst, None
    )
    user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
    user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW)
    return hwnd


def argb(a: int, r: int, g: int, b: int) -> int:
    return ((a & 0xFF) << 24) | ((r & 0xFF) << 16) | ((g & 0xFF) << 8) | (b & 0xFF)


def make_cyber_click_wav(base_freq: float, hi_freq: float, duration_s: float, volume: float = 0.95) -> bytes:
    """Synthesize a crisp, loud high-tech crystal/mechanical click .wav."""
    sr = 44100
    n_samples = int(sr * duration_s)
    buf = io.BytesIO()
    rng = random.Random(42)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            t_s = i / sr
            t = i / n_samples
            # Punchy 2ms percussive snap + clean glassy harmonic ping
            snap = (rng.uniform(-1.0, 1.0)) * math.exp(-t_s * 750.0) * 0.90
            ping = (
                0.55 * math.sin(2.0 * math.pi * base_freq * t_s)
                + 0.30 * math.sin(2.0 * math.pi * hi_freq * t_s)
                + 0.25 * math.sin(2.0 * math.pi * (base_freq * 0.5) * t_s)
            ) * math.exp(-t * 7.5)
            attack = min(1.0, i / 8.0)
            sample = max(-1.0, min(1.0, (snap + ping) * attack * volume))
            val = int(sample * 32767)
            frames += struct.pack("<h", val)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def make_sukuna_cleave_wav(volume: float = 0.94) -> bytes:
    """Synthesize a supersonic Doppler anime Cleave slash (*ZWHIP-KSH!*, ~125ms): fast FM pitch-zip + comb-blade edge."""
    sr = 44100
    dur = 0.125
    n_samples = int(sr * dur)
    buf = io.BytesIO()
    rng = random.Random(77)
    # Short 24-sample comb delay buffer turns raw air noise into a taut razor-blade edge (never flat paper hiss!)
    comb = [0.0] * 32
    c_idx = 0
    bp = lp = 0.0
    ph_zip = ph_mod = ph_th = 0.0
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            t_s = i / sr
            u = i / n_samples

            # 1) Supersonic Doppler blade-zip (3800Hz -> 240Hz logarithmic plunge in 35ms with subtle FM grit!)
            f_zip = 240.0 + 3560.0 * math.exp(-t_s * 68.0)
            ph_mod += 2.0 * math.pi * (f_zip * 1.414) / sr
            ph_zip += 2.0 * math.pi * f_zip / sr
            fm_idx = 1.9 * math.exp(-t_s * 42.0)
            zip_env = (1.0 - math.exp(-t_s * 650.0)) * math.exp(-t_s * 36.0)
            blade_zip = math.sin(ph_zip + fm_idx * math.sin(ph_mod)) * zip_env * 0.72

            # 2) Comb-resonated razor air-edge (tight high-Q sweep -> sleek sword cut, zero paper static!)
            xn = rng.uniform(-1.0, 1.0)
            c_del = comb[c_idx]
            comb_out = xn + 0.62 * c_del
            comb[c_idx] = comb_out * 0.5
            c_idx = (c_idx + 1) % 21  # ~2.1 kHz subtle blade-sheen resonance
            fc = 900.0 + 5200.0 * math.exp(-t_s * 46.0)
            f = min(0.84, 2.0 * math.sin(math.pi * fc / sr))
            hp = comb_out - lp - 0.24 * bp
            bp += f * hp
            lp += f * bp
            edge = bp * (1.0 - math.exp(-t_s * 500.0)) * math.exp(-t_s * 30.0) * 0.58

            # 3) Tight kinetic severing punch (190Hz -> 52Hz)
            f_th = 52.0 + 140.0 * math.exp(-t_s * 70.0)
            ph_th += 2.0 * math.pi * f_th / sr
            punch = math.sin(ph_th) * math.exp(-t_s * 48.0) * 0.52

            attack = min(1.0, i / 12.0)
            tail = 1.0 if u < 0.80 else max(0.0, 1.0 - (u - 0.80) / 0.20)
            sample = math.tanh((blade_zip + edge + punch) * attack * tail * 1.25) * volume
            frames += struct.pack("<h", int(max(-1.0, min(1.0, sample)) * 32767))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def make_sukuna_wcs_wav(volume: float = 0.96) -> bytes:
    """Synthesize a massive anime World-Cutting Slash (*ZING-KZZZHWOM!*, ~340ms): dual Doppler FM rift-zip + cinema bass drop."""
    sr = 44100
    dur = 0.340
    n_samples = int(sr * dur)
    buf = io.BytesIO()
    rng = random.Random(108)
    comb = [0.0] * 36
    c_idx = 0
    bp = lp = 0.0
    ph_pre = ph_z1 = ph_z2 = ph_m = ph_s1 = ph_s2 = 0.0
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            t_s = i / sr
            u = i / n_samples

            # 1) 0..28ms: Razor blade-draw rising zip (1100Hz -> 4800Hz — instant anime pre-cut tension!)
            if t_s < 0.032:
                u_p = t_s / 0.032
                f_pre = 1100.0 + 3700.0 * (u_p ** 1.4)
                ph_pre += 2.0 * math.pi * f_pre / sr
                pre = math.sin(ph_pre) * math.sin(u_p * math.pi) * 0.42
            else:
                pre = 0.0

            # 2) t >= 22ms: Colossal dual-detuned supersonic FM Doppler slash plunge (5000Hz -> 78Hz!)
            if t_s >= 0.022:
                ti = t_s - 0.022
                f_z1 = 78.0 + 4920.0 * math.exp(-ti * 24.0)
                f_z2 = 84.0 + 4450.0 * math.exp(-ti * 20.5)
                ph_m += 2.0 * math.pi * (f_z1 * 1.618) / sr
                ph_z1 += 2.0 * math.pi * f_z1 / sr
                ph_z2 += 2.0 * math.pi * f_z2 / sr
                fm_amt = 2.6 * math.exp(-ti * 16.0)
                z_env = (1.0 - math.exp(-ti * 450.0)) * math.exp(-ti * 12.5)
                rift_zip = (
                    0.55 * math.sin(ph_z1 + fm_amt * math.sin(ph_m))
                    + 0.45 * math.sin(ph_z2 - fm_amt * 0.7 * math.sin(ph_m))
                ) * z_env * 0.82

                # Comb-resonated high-Q blade-tear streak (sleek tearing space, zero paper hiss!)
                xn = rng.uniform(-1.0, 1.0)
                c_out = xn + 0.68 * comb[c_idx]
                comb[c_idx] = c_out * 0.5
                c_idx = (c_idx + 1) % 27
                fc = 320.0 + 5800.0 * math.exp(-ti * 18.0)
                f = min(0.84, 2.0 * math.sin(math.pi * fc / sr))
                hp = c_out - lp - 0.20 * bp
                bp += f * hp
                lp += f * bp
                tear = bp * (1.0 - math.exp(-ti * 380.0)) * math.exp(-ti * 13.0) * 0.55

                # 3) Deep cinematic space-cut sub-bass pressure drop (118Hz -> 34Hz w/ ominous beat tremor!)
                f_s1 = 34.0 + 84.0 * math.exp(-ti * 15.0)
                ph_s1 += 2.0 * math.pi * f_s1 / sr
                ph_s2 += 2.0 * math.pi * (f_s1 + 3.2) / sr
                sub_env = (1.0 - math.exp(-ti * 220.0)) * math.exp(-ti * 8.2)
                sub = (0.72 * math.sin(ph_s1) + 0.28 * math.sin(ph_s2)) * sub_env * 0.95
                main_hit = rift_zip + tear + sub
            else:
                main_hit = 0.0

            attack = min(1.0, i / 14.0)
            tail = 1.0 if u < 0.82 else max(0.0, 1.0 - (u - 0.82) / 0.18)
            sample = math.tanh((pre + main_hit) * attack * tail * 1.18) * volume
            frames += struct.pack("<h", int(max(-1.0, min(1.0, sample)) * 32767))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class _GdiPlusAdapter:
    def __init__(self, gfx):
        self.gfx = gfx
        self.pen = ctypes.c_void_p()
        self.brush = ctypes.c_void_p()

    def line(self, x0, y0, x1, y1, r, g, b, a, width=1.5):
        if a < 4:
            return
        gdiplus.GdipCreatePen1(argb(a, r, g, b), ctypes.c_float(width), 2, ctypes.byref(self.pen))
        gdiplus.GdipDrawLine(self.gfx, self.pen, ctypes.c_float(x0), ctypes.c_float(y0), ctypes.c_float(x1), ctypes.c_float(y1))
        gdiplus.GdipDeletePen(self.pen)

    def circle(self, cx, cy, rad, r, g, b, a, fill=True, width=1.5):
        if a < 4 or rad <= 0.2:
            return
        if fill:
            gdiplus.GdipCreateSolidFill(argb(a, r, g, b), ctypes.byref(self.brush))
            gdiplus.GdipFillEllipse(self.gfx, self.brush, ctypes.c_float(cx - rad), ctypes.c_float(cy - rad), ctypes.c_float(rad * 2), ctypes.c_float(rad * 2))
            gdiplus.GdipDeleteBrush(self.brush)
        else:
            gdiplus.GdipCreatePen1(argb(a, r, g, b), ctypes.c_float(width), 2, ctypes.byref(self.pen))
            gdiplus.GdipDrawEllipse(self.gfx, self.pen, ctypes.c_float(cx - rad), ctypes.c_float(cy - rad), ctypes.c_float(rad * 2), ctypes.c_float(rad * 2))
            gdiplus.GdipDeletePen(self.pen)

    def rect(self, x, y, w, h, r, g, b, a):
        if a < 4 or w <= 0 or h <= 0:
            return
        gdiplus.GdipCreateSolidFill(argb(a, r, g, b), ctypes.byref(self.brush))
        gdiplus.GdipFillRectangle(self.gfx, self.brush, ctypes.c_float(x), ctypes.c_float(y), ctypes.c_float(w), ctypes.c_float(h))
        gdiplus.GdipDeleteBrush(self.brush)

    def poly(self, pts, r, g, b, a):
        if a < 4 or len(pts) < 3:
            return
        arr = (POINTF * len(pts))(*[POINTF(float(px), float(py)) for px, py in pts])
        gdiplus.GdipCreateSolidFill(argb(a, r, g, b), ctypes.byref(self.brush))
        gdiplus.GdipFillPolygon(self.gfx, self.brush, arr, len(pts), 0)
        gdiplus.GdipDeleteBrush(self.brush)


_last_topmost_ts = 0.0
_small_dib = {"screen_dc": None, "mem_dc": None, "hbmp": None, "old_bmp": None, "bits_ptr": None}


def _acquire_dib(w: int, h: int):
    if w <= 384 and h <= 384:
        sd = _small_dib
        if sd["mem_dc"] is None:
            screen_dc = user32.GetDC(None)
            mem_dc = gdi32.CreateCompatibleDC(screen_dc)
            bmi = BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = 384
            bmi.bmiHeader.biHeight = -384
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bits_ptr = ctypes.c_void_p()
            hbmp = gdi32.CreateDIBSection(mem_dc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0)
            old_bmp = gdi32.SelectObject(mem_dc, hbmp)
            sd["screen_dc"] = screen_dc
            sd["mem_dc"] = mem_dc
            sd["hbmp"] = hbmp
            sd["old_bmp"] = old_bmp
            sd["bits_ptr"] = bits_ptr
        ctypes.memset(sd["bits_ptr"], 0, 384 * h * 4)
        return sd["screen_dc"], sd["mem_dc"], None, None, True
    screen_dc = user32.GetDC(None)
    mem_dc = gdi32.CreateCompatibleDC(screen_dc)
    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = w
    bmi.bmiHeader.biHeight = -h
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bits_ptr = ctypes.c_void_p()
    hbmp = gdi32.CreateDIBSection(mem_dc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0)
    old_bmp = gdi32.SelectObject(mem_dc, hbmp)
    ctypes.memset(bits_ptr, 0, w * h * 4)
    return screen_dc, mem_dc, hbmp, old_bmp, False


def render_effects(
    hwnd,
    ripples,
    laser_pts,
    now: float,
    cfg: dict,
    chrono_mode: str = "normal",
    chrono_progress: float = 0.0,
    cursor_pos: tuple[float, float] | None = None,
    chrono_history: list | None = None,
):
    global _last_topmost_ts
    xs = [r[0] for r in ripples] + [p[0] for p in laser_pts]
    ys = [r[1] for r in ripples] + [p[1] for p in laser_pts]
    if chrono_mode != "normal":
        if cursor_pos is not None:
            xs.append(cursor_pos[0])
            ys.append(cursor_pos[1])
        if chrono_history and chrono_mode == "rewind":
            xs.extend(p[0] for p in chrono_history[-24:])
            ys.extend(p[1] for p in chrono_history[-24:])
    if not xs or not ys:
        return
    ripple_max_rad = float(cfg.get("ripple_size", 28))
    pad = max(120, int(ripple_max_rad * 2.7) + 32)
    left = int(min(xs)) - pad
    top = int(min(ys)) - pad
    w = max(16, min(1400, int(max(xs)) + pad - left))
    h = max(16, min(1400, int(max(ys)) + pad - top))

    # Ensure overlay stays visible & topmost without spamming SetWindowPos every frame (prevents DWM Z-order lag)
    if not user32.IsWindowVisible(hwnd):
        user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
        user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW)
        _last_topmost_ts = now
    elif (now - _last_topmost_ts) >= 2.0:
        user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        _last_topmost_ts = now

    screen_dc, mem_dc, temp_hbmp, temp_old, is_cached = _acquire_dib(w, h)

    gfx = ctypes.c_void_p()
    gdiplus.GdipCreateFromHDC(mem_dc, ctypes.byref(gfx))
    gdiplus.GdipSetSmoothingMode(gfx, 4)  # AntiAlias

    adapter = _GdiPlusAdapter(gfx)

    trail_style = cfg.get("trail_style", "laser")
    max_laser_age = float(cfg.get("trail_length", 0.26))
    trail_op = float(cfg.get("trail_opacity", 0.90))
    trail_rgb = hex_to_rgb_tuple(cfg.get("trail_color", "#00ebff"))

    # 0. Mouse Trail (all 23 creative styles via shared engine)
    if trail_style != "none" and len(laser_pts) >= 2:
        draw_trail(adapter, laser_pts, left, top, now, trail_style, trail_rgb, max_laser_age, trail_op)

    ripple_style = cfg.get("ripple_style", "subtle")
    max_ripple_age = float(cfg.get("ripple_duration", 0.28))
    ripple_op = float(cfg.get("ripple_opacity", 0.75))

    # 1. Click Ripples (all 24 creative styles via shared engine)
    if ripple_style != "none":
        for r_item in ripples:
            rx, ry, col_rgb, born = r_item[0], r_item[1], r_item[2], r_item[3]
            t = (now - born) / max_ripple_age
            if t >= 1.0:
                continue
            draw_ripple(adapter, rx - left, ry - top, t, ripple_style, col_rgb, ripple_max_rad, ripple_op, seed_val=born)

    # 2. Active Add-on live desktop motion & click behaviors (disabled on 4D Tesseract)
    is_4d = (cfg.get("border_style") == "hypercube_4d") or (cfg.get("preset") == "tesseract_4d")
    active_addons = [] if is_4d else [a for a in (cfg.get("addons") or []) if a and a != "none"]
    if active_addons:
        p_rgb = hex_to_rgb_tuple(cfg.get("primary_color", "#00ebff"))
        s_rgb = hex_to_rgb_tuple(cfg.get("secondary_color", "#00ebff"))
        c_rgb = hex_to_rgb_tuple(cfg.get("core_color", "#ffffff"))
        draw_addon_behavior_fx(
            adapter,
            laser_pts if trail_style != "none" else [],
            ripples if ripple_style != "none" else [],
            left,
            top,
            now,
            active_addons[0],
            p_rgb,
            s_rgb,
            c_rgb,
            opacity=min(trail_op, 0.95),
            chrono_mode=chrono_mode,
            chrono_progress=chrono_progress,
            cursor_pos=cursor_pos,
            chrono_history=chrono_history,
            ripple_dur=max_ripple_age,
            ripple_size=ripple_max_rad,
        )

    gdiplus.GdipDeleteGraphics(gfx)

    dst_pt = POINT(left, top)
    wnd_sz = SIZE(w, h)
    src_pt = POINT(0, 0)
    blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
    ulw_ok = user32.UpdateLayeredWindow(
        hwnd, screen_dc, ctypes.byref(dst_pt), ctypes.byref(wnd_sz),
        mem_dc, ctypes.byref(src_pt), 0, ctypes.byref(blend), ULW_ALPHA
    )
    if not ulw_ok:
        err = ctypes.get_last_error()
        with open(LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write(f"UpdateLayeredWindow failed: err={err}, w={w}, h={h}\n")

    if not is_cached:
        gdi32.SelectObject(mem_dc, temp_old)
        gdi32.DeleteObject(temp_hbmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(None, screen_dc)


def clear_overlay(hwnd):
    screen_dc = user32.GetDC(None)
    mem_dc = gdi32.CreateCompatibleDC(screen_dc)
    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = 4
    bmi.bmiHeader.biHeight = -4
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bits_ptr = ctypes.c_void_p()
    hbmp = gdi32.CreateDIBSection(mem_dc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0)
    old_bmp = gdi32.SelectObject(mem_dc, hbmp)
    ctypes.memset(bits_ptr, 0, 64)
    dst_pt = POINT(0, 0)
    wnd_sz = SIZE(4, 4)
    src_pt = POINT(0, 0)
    blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
    user32.UpdateLayeredWindow(hwnd, screen_dc, ctypes.byref(dst_pt), ctypes.byref(wnd_sz), mem_dc, ctypes.byref(src_pt), 0, ctypes.byref(blend), ULW_ALPHA)
    gdi32.SelectObject(mem_dc, old_bmp)
    gdi32.DeleteObject(hbmp)
    gdi32.DeleteDC(mem_dc)
    user32.ReleaseDC(None, screen_dc)


def _cfg_sig() -> tuple[int, int]:
    if not os.path.exists(CONFIG_PATH):
        return (0, 0)
    try:
        st = os.stat(CONFIG_PATH)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def main():
    if os.path.exists(PID_PATH):
        try:
            old_pid = int(open(PID_PATH, "r", encoding="utf-8").read().strip())
            if old_pid != os.getpid():
                subprocess.run(["taskkill", "/PID", str(old_pid), "/F"], capture_output=True, creationflags=0x08000000)
        except Exception:
            pass
    with open(PID_PATH, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))

    gp_token = ctypes.c_ulonglong()
    gp_in = GdiplusStartupInput(1, None, False, False)
    gdiplus.GdiplusStartup(ctypes.byref(gp_token), ctypes.byref(gp_in), None)

    hwnd = create_overlay_window()
    msg = wintypes.MSG()
    pt = POINT()
    ci = CURSORINFO()
    ci.cbSize = ctypes.sizeof(CURSORINFO)
    wav_left_path = os.path.join(BASE_DIR, "click_left.wav")
    wav_right_path = os.path.join(BASE_DIR, "click_right.wav")
    wav_sukuna_left = os.path.join(BASE_DIR, "click_sukuna_left.wav")
    wav_sukuna_right = os.path.join(BASE_DIR, "click_sukuna_right.wav")
    with open(wav_left_path, "wb") as wf:
        wf.write(make_cyber_click_wav(2600.0, 5200.0, 0.036, volume=0.18))
    with open(wav_right_path, "wb") as wf:
        wf.write(make_cyber_click_wav(1850.0, 3700.0, 0.044, volume=0.18))
    with open(wav_sukuna_left, "wb") as wf:
        wf.write(make_sukuna_cleave_wav(volume=0.028))
    with open(wav_sukuna_right, "wb") as wf:
        wf.write(make_sukuna_wcs_wav(volume=0.032))

    def _get_monitor_hz():
        try:
            class DEVMODEW(ctypes.Structure):
                _fields_ = [
                    ("dmDeviceName", ctypes.c_wchar * 32),
                    ("dmSpecVersion", ctypes.c_uint16),
                    ("dmDriverVersion", ctypes.c_uint16),
                    ("dmSize", ctypes.c_uint16),
                    ("dmDriverExtra", ctypes.c_uint16),
                    ("dmFields", ctypes.c_uint32),
                    ("dmOrientation", ctypes.c_int16),
                    ("dmPaperSize", ctypes.c_int16),
                    ("dmPaperLength", ctypes.c_int16),
                    ("dmPaperWidth", ctypes.c_int16),
                    ("dmScale", ctypes.c_int16),
                    ("dmCopies", ctypes.c_int16),
                    ("dmDefaultSource", ctypes.c_int16),
                    ("dmPrintQuality", ctypes.c_int16),
                    ("dmColor", ctypes.c_int16),
                    ("dmDuplex", ctypes.c_int16),
                    ("dmYResolution", ctypes.c_int16),
                    ("dmTTOption", ctypes.c_int16),
                    ("dmCollate", ctypes.c_int16),
                    ("dmFormName", ctypes.c_wchar * 32),
                    ("dmLogPixels", ctypes.c_uint16),
                    ("dmBitsPerPel", ctypes.c_uint32),
                    ("dmPelsWidth", ctypes.c_uint32),
                    ("dmPelsHeight", ctypes.c_uint32),
                    ("dmDisplayFlags", ctypes.c_uint32),
                    ("dmDisplayFrequency", ctypes.c_uint32),
                ]
            dm = DEVMODEW()
            dm.dmSize = ctypes.sizeof(DEVMODEW)
            if user32.EnumDisplaySettingsW(None, -1, ctypes.byref(dm)) and dm.dmDisplayFrequency >= 60:
                return min(int(dm.dmDisplayFrequency), 240)
        except Exception:
            pass
        return 120

    target_hz = min(_get_monitor_hz(), 70)
    active_dt = max(0.014, 1.0 / target_hz)
    ripples = []     # [x, y, (r, g, b), born_time]
    laser_pts = []   # [x, y, born_time]
    cfg = load_config()
    last_cfg_check = 0.0
    last_cfg_sig = _cfg_sig()
    was_l = False
    was_r = False
    cleared = True
    chrono_sched = ChronoweaveScheduler(time.perf_counter())
    chrono_active = ("chrono_pendulum" in (cfg.get("addons") or []))
    chrono_history = []
    cur_pos: tuple[float, float] | None = None

    try:
        while True:
            while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                if msg.message == 0x0012:
                    return
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))

            now = time.perf_counter()
            if now - last_cfg_check >= 0.20:
                last_cfg_check = now
                sig = _cfg_sig()
                if sig != last_cfg_sig:
                    last_cfg_sig = sig
                    cfg = load_config()
                    now_chrono = ("chrono_pendulum" in (cfg.get("addons") or []))
                    if now_chrono != chrono_active:
                        chrono_active = now_chrono
                        chrono_sched.reset(now)
                        chrono_history.clear()
                        if not chrono_active:
                            threading.Thread(target=apply_chrono_variant, args=("normal",), daemon=True).start()

            max_ripple_age = float(cfg.get("ripple_duration", 0.22))
            max_laser_age = float(cfg.get("trail_length", 0.26))
            trail_style = cfg.get("trail_style", "laser")
            ripple_style = cfg.get("ripple_style", "subtle")
            sound_enabled = bool(cfg.get("sound_enabled", True))
            rc_left = hex_to_rgb_tuple(cfg.get("ripple_color", "#00ebff"))
            rc_right = hex_to_rgb_tuple(cfg.get("ripple_right_color", "#9d6bff"))

            # Hide/skip ONLY when GetCursorInfo succeeds AND cursor is explicitly hidden (in-game)
            ci.cbSize = ctypes.sizeof(CURSORINFO)
            ok_ci = user32.GetCursorInfo(ctypes.byref(ci))
            if ok_ci and not (ci.flags & CURSOR_SHOWING):
                ripples.clear()
                laser_pts.clear()
                was_l = False
                was_r = False
                if not cleared:
                    clear_overlay(hwnd)
                    cleared = True
                time.sleep(0.04)
                continue

            l_down = bool(user32.GetAsyncKeyState(0x01) & 0x8000)
            r_down = bool(user32.GetAsyncKeyState(0x02) & 0x8000)

            has_pos = bool(user32.GetCursorPos(ctypes.byref(pt)))
            if has_pos:
                cur_pos = (float(pt.x), float(pt.y))
                if chrono_active:
                    if not chrono_history or math.hypot(cur_pos[0] - chrono_history[-1][0], cur_pos[1] - chrono_history[-1][1]) >= 3.0:
                        chrono_history.append([cur_pos[0], cur_pos[1], now])
                    chrono_history = [p for p in chrono_history if (now - p[2]) <= 2.6]
            if has_pos and trail_style != "none":
                mx, my = float(pt.x), float(pt.y)
                if not laser_pts or math.hypot(mx - laser_pts[-1][0], my - laser_pts[-1][1]) >= 4.0:
                    laser_pts.append([mx, my, now])
                    if len(laser_pts) > 22:
                        laser_pts = laser_pts[-22:]
            elif trail_style == "none":
                laser_pts.clear()

            chrono_mode, chrono_prog = "normal", 0.0
            if chrono_active:
                chrono_mode, chrono_changed, chrono_prog = chrono_sched.update(now)
                if chrono_changed:
                    threading.Thread(target=apply_chrono_variant, args=(chrono_mode,), daemon=True).start()

            is_sukuna_sfx = (cfg.get("preset") == "crimson_katana")
            if l_down and not was_l:
                if sound_enabled:
                    winsound.PlaySound(wav_sukuna_left if is_sukuna_sfx else wav_left_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                if has_pos and ripple_style != "none":
                    ripples.append([float(pt.x), float(pt.y), rc_left, now, False])
            if r_down and not was_r:
                if sound_enabled:
                    winsound.PlaySound(wav_sukuna_right if is_sukuna_sfx else wav_right_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                if has_pos and ripple_style != "none":
                    ripples.append([float(pt.x), float(pt.y), rc_right, now, True])

            if len(ripples) > 10:
                ripples = ripples[-10:]
            was_l = l_down
            was_r = r_down

            ripples = [r for r in ripples if (now - r[3]) <= max_ripple_age]
            laser_pts = [p for p in laser_pts if (now - p[2]) <= max_laser_age]

            # 0. Mouse Trail / Ripples / Chronoweave Anomaly Overlay
            if ripples or len(laser_pts) >= 2 or (chrono_active and chrono_mode != "normal" and cur_pos is not None):
                if not user32.IsWindow(hwnd):
                    hwnd = create_overlay_window()
                render_effects(
                    hwnd, ripples, laser_pts, now, cfg,
                    chrono_mode=chrono_mode,
                    chrono_progress=chrono_prog,
                    cursor_pos=cur_pos,
                    chrono_history=chrono_history,
                )
                cleared = False
                rem = active_dt - (time.perf_counter() - now)
                if rem > 0.001:
                    time.sleep(rem)
            else:
                if not cleared:
                    clear_overlay(hwnd)
                    cleared = True
                time.sleep(0.020)
    except Exception:
        import traceback
        with open(LOG_PATH, "w", encoding="utf-8") as lf:
            traceback.print_exc(file=lf)
    finally:
        if chrono_sched.active_mode != "normal":
            try:
                apply_chrono_variant("normal")
            except Exception:
                pass
        gdiplus.GdiplusShutdown(gp_token)
        if os.path.exists(PID_PATH):
            try:
                os.remove(PID_PATH)
            except OSError:
                pass


if __name__ == "__main__":
    main()
