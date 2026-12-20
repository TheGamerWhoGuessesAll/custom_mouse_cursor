import ctypes
from ctypes import wintypes
import json
import os
import shutil
import winreg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKUP_PATH = os.path.join(BASE_DIR, "cursor_backup.json")
STATE_PATH = os.path.join(BASE_DIR, "cursor_state.json")
ACTIVE_ROOT = os.path.join(BASE_DIR, "active_cursors")
CHRONO_DIR = os.path.join(ACTIVE_ROOT, "chrono_variants")
REG_PATH = r"Control Panel\Cursors"

CURSOR_FILES = {
    "Arrow": "cyber_prism_arrow.ani",
    "Hand": "cyber_prism_arrow.ani",
    "Help": "cyber_prism_help.ani",
    "NWPen": "cyber_prism_pen.ani",
    "IBeam": "cyber_prism_ibeam.ani",
    "AppStarting": "cyber_prism_busy.ani",
    "Wait": "cyber_prism_busy.ani",
    "Crosshair": "cyber_prism_crosshair.ani",
    "SizeNS": "cyber_prism_sizens.ani",
    "SizeWE": "cyber_prism_sizewe.ani",
    "SizeNWSE": "cyber_prism_sizenwse.ani",
    "SizeNESW": "cyber_prism_sizenesw.ani",
    "SizeAll": "cyber_prism_sizeall.ani",
    "UpArrow": "cyber_prism_uparrow.ani",
    "No": "cyber_prism_no.ani",
}

SPI_SETCURSORS = 0x0057
SPIF_UPDATEINIFILE = 0x0001
WM_SETTINGCHANGE = 0x001A
HWND_BROADCAST = 0xFFFF


def backup_current_cursors():
    data = {}
    if os.path.exists(BACKUP_PATH):
        try:
            with open(BACKUP_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}

    updated = False
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_PATH, 0, winreg.KEY_READ) as k:
        for name in list(CURSOR_FILES.keys()) + ["", "Scheme Source"]:
            if name in data:
                continue
            try:
                val, reg_type = winreg.QueryValueEx(k, name)
                data[name] = {"value": val, "type": reg_type}
            except FileNotFoundError:
                data[name] = {"value": "", "type": winreg.REG_EXPAND_SZ}
            updated = True

    if updated or not os.path.exists(BACKUP_PATH):
        with open(BACKUP_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"Updated cursor backup at {BACKUP_PATH}")


def reload_system_cursors():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SystemParametersInfoW.argtypes = [
        wintypes.UINT,
        wintypes.UINT,
        wintypes.LPVOID,
        wintypes.UINT,
    ]
    user32.SystemParametersInfoW.restype = wintypes.BOOL
    ok = user32.SystemParametersInfoW(SPI_SETCURSORS, 0, None, 0)
    if not ok:
        err = ctypes.get_last_error()
        if err != 0:
            raise ctypes.WinError(err)

    # Non-blocking broadcast so all open windows refresh cursor handles without stalling on hung windows
    try:
        user32.SendNotifyMessageW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPCWSTR,
        ]
        user32.SendNotifyMessageW.restype = wintypes.BOOL
        user32.SendNotifyMessageW(HWND_BROADCAST, WM_SETTINGCHANGE, SPI_SETCURSORS, "Cursors")
    except Exception:
        pass


def _next_slot() -> str:
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH, "r", encoding="utf-8") as f:
                st = json.load(f)
            if st.get("slot") == "a":
                return "b"
        except Exception:
            pass
    return "a"


def apply_cursor_size(px: int):
    win_px = max(24, min(192, int(px)))
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_PATH, 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, "CursorBaseSize", 0, winreg.REG_DWORD, win_px)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT, wintypes.LPVOID, wintypes.UINT]
    user32.SystemParametersInfoW.restype = wintypes.BOOL
    user32.SystemParametersInfoW(0x2029, 0, ctypes.c_void_p(win_px), SPIF_UPDATEINIFILE)


def apply_custom(primary_only: bool = False):
    targets = {"Arrow": CURSOR_FILES["Arrow"], "Hand": CURSOR_FILES["Hand"]} if primary_only else CURSOR_FILES
    for name, fname in targets.items():
        src = os.path.join(BASE_DIR, fname)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing cursor file for {name}: {src}")

    if not primary_only:
        backup_current_cursors()

    # Alternate slot_a <-> slot_b so Windows never serves cached .ani handles or locks files in use
    slot = _next_slot()
    slot_dir = os.path.join(ACTIVE_ROOT, f"slot_{slot}")
    os.makedirs(slot_dir, exist_ok=True)

    copied = set()
    for fname in targets.values():
        if fname in copied:
            continue
        shutil.copy2(os.path.join(BASE_DIR, fname), os.path.join(slot_dir, fname))
        copied.add(fname)

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_PATH, 0, winreg.KEY_SET_VALUE) as k:
        for name, fname in targets.items():
            dst = os.path.join(slot_dir, fname)
            winreg.SetValueEx(k, name, 0, winreg.REG_EXPAND_SZ, dst)
            print(f"Set {name} -> slot_{slot}/{fname}")
        winreg.SetValueEx(k, "", 0, winreg.REG_SZ, f"Cyber-Prism ({slot.upper()})")
        winreg.SetValueEx(k, "Scheme Source", 0, winreg.REG_DWORD, 0)

    reload_system_cursors()
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump({"enabled": True, "slot": slot}, f)
    print("Cyber-Prism cursors are now ACTIVE system-wide!")


def apply_chrono_variant(variant: str) -> bool:
    """Instantaneously swap primary pointer to a Chronoweave time-anomaly .ani variant."""
    slot = "a"
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH, "r", encoding="utf-8") as f:
                st = json.load(f)
            if not st.get("enabled", True):
                return False
            if st.get("slot") in ("a", "b"):
                slot = st["slot"]
        except Exception:
            pass

    if variant == "normal":
        dst = os.path.join(ACTIVE_ROOT, f"slot_{slot}", CURSOR_FILES["Arrow"])
    elif variant in ("rewind", "overdrive", "dilate"):
        dst = os.path.join(CHRONO_DIR, f"arrow_{variant}.ani")
    else:
        return False

    if not os.path.exists(dst):
        return False

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_PATH, 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, "Arrow", 0, winreg.REG_EXPAND_SZ, dst)
        winreg.SetValueEx(k, "Hand", 0, winreg.REG_EXPAND_SZ, dst)
    reload_system_cursors()
    return True


if __name__ == "__main__":
    apply_custom()
