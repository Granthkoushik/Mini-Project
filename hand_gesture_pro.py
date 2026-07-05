"""
╔══════════════════════════════════════════════════════════════════════════╗
║          GestureOS  —  Daily Use Hand Gesture Controller  v8.0           ║
╠══════════════════════════════════════════════════════════════════════════╣
║  INSTALL:  pip install opencv-python mediapipe pyautogui pyttsx3 numpy   ║
║  RUN:      python gesture_control.py                                     ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  ── MOUSE MODE ─────────────────────────────────────────────────────     ║
║   ☝  ONE finger up     →  Move Cursor                                   ║
║   ✌  TWO fingers up    →  Left Click  (hold 0.5s = Double Click)        ║
║   🤏  PINCH             →  Right Click                                   ║
║   ✊  FIST              →  Drag  (move hand while fist = drag&move)      ║
║   👍  THUMB UP          →  Scroll Up                                     ║
║
║   👎  THUMB DOWN        →  Scroll Down                                  ║
║                                                                         ║
║  ── MEDIA MODE ─────────────────────────────────────────────────────    ║
║   ✊  FIST              →  Play / Pause                                 ║
║   -👍  THUMB UP          →  Volume Up                                    ║
║   -👎  THUMB DOWN        →  Volume Down                                  ║
║   ☝  ONE finger up     →  Next Track                                   ║
║                                                                         ║
║  ── BROWSER MODE ───────────────────────────────────────────────────    ║
║   -☝  ONE finger up     →  Open Browser (Chrome/Edge/Firefox auto-detect)║
║   -✌  TWO fingers up    →  New Tab                                      ║
║   ✊  FIST              →  Browser Back                                 ║
║                                                                         ║
║  ── SYSTEM MODE ────────────────────────────────────────────────────    ║
║   -✊  FIST  (hold 2s)   →  Lock PC                                      ║
║                                                                         ║
║  ── ALWAYS ─────────────────────────────────────────────────────────    ║
║   🖐  OPEN PALM (1s)    →  Switch Mode (MOUSE→MEDIA→BROWSER→SYSTEM)     ║
║   🖐  OPEN PALM (3s)    →  Exit App                                     ║
║   Q  Keyboard           →  Quit                                         ║
╚═════════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

try:
    import pyttsx3
    TTS_OK = True
except ImportError:
    TTS_OK = False
    print("[INFO] Voice disabled.  pip install pyttsx3")

try:
    import tkinter as tk
    TK_OK = True
except ImportError:
    TK_OK = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("GestureOS")

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Cfg:
    # camera
    cam:   int   = 0
    cam_w: int   = 1280
    cam_h: int   = 720
    flip:  bool  = True

    # mediapipe
    det:   float = 0.72
    trk:   float = 0.72

    # ── finger-extension thresholds (palm-size normalised) ────────────────────
    # finger UP:  vertical > ext_k  AND  angle > ext_ang  AND  tip farther than PIP
    # finger DOWN: vertical < curl_k  OR  angle < curl_ang
    # AMBIGUOUS   → keep last known state (hysteresis, no flicker)
    ext_k:    float = 0.08     # (pip.y - tip.y) / palm_size
    ext_ang:  float = 142.0    # joint angle at PIP (degrees)
    curl_k:   float = 0.01     # below this → finger definitely curled
    curl_ang: float = 112.0    # below this → finger definitely curled

    # thumb thresholds (2-of-3 voting)
    th_spr:   float = 0.28     # dist(tip4, idx_mcp5) / palm
    th_tip:   float = 0.30     # dist(tip4, tip8)     / palm
    th_ang:   float = 128.0    # IP joint angle

    # PINCH: only fires when index is clearly curled
    # This is what was breaking scroll — pinch was stealing THUMB_UP
    pinch_r:  float = 0.27     # dist(tip4, tip8) / palm < this
    pinch_idx_max: float = 0.04 # index (pip.y-tip.y)/palm MUST be < this
                                 # (index curled) before pinch activates

    # timing
    click_hold:   float = 0.18   # TWO_UP held → left click
    dclick_hold:  float = 0.50   # TWO_UP held longer → double click
    action_cd:    float = 0.55   # general action cooldown
    scroll_cd:    float = 0.10   # scroll repeat speed (fast)
    vol_cd:       float = 0.16   # volume repeat speed
    mode_hold:    float = 1.00   # OPEN_PALM hold → switch mode
    exit_hold:    float = 3.00   # OPEN_PALM hold → exit
    lock_hold:    float = 2.00   # FIST in SYSTEM → lock

    # mouse
    smooth_n:  int   = 5
    gain:      float = 1.18
    dead_px:   int   = 3
    scroll_n:  int   = 4

    # colours BGR
    NEON  = (80,  255, 210)
    DIM   = (35,   90,  75)
    BLACK = ( 4,    6,   8)
    WHITE = (226, 255, 248)
    AMBER = (  0, 200, 255)

C = Cfg()

_MC = {
    "MOUSE":   (80,  255, 210),
    "MEDIA":   ( 0,  200, 255),
    "BROWSER": (255, 160,  40),
    "SYSTEM":  ( 60,  40, 220),
}


# ══════════════════════════════════════════════════════════════════════════════
#  ENUMS
# ══════════════════════════════════════════════════════════════════════════════
class Mode(Enum):
    MOUSE   = auto()
    MEDIA   = auto()
    BROWSER = auto()
    SYSTEM  = auto()

class G(Enum):
    OPEN_PALM  = "Open Palm"
    FIST       = "Fist ✊"
    ONE_UP     = "Point ☝"
    TWO_UP     = "Two ✌"
    PINCH      = "Pinch 🤏"
    THUMB_UP   = "Thumb Up 👍"
    THUMB_DOWN = "Thumb Down 👎"
    NONE       = "—"

_MODES = [Mode.MOUSE, Mode.MEDIA, Mode.BROWSER, Mode.SYSTEM]

_SHEET = {
    Mode.MOUSE:   ["☝  move cursor", "✌  click (hold=dbl)", "🤏  right click",
                   "✊  fist = drag", "👍  scroll up", "👎  scroll down"],
    Mode.MEDIA:   ["✊  play/pause", "👍  vol up", "👎  vol down", "☝  next track"],
    Mode.BROWSER: ["☝  open browser", "✌  new tab", "✊  back"],
    Mode.SYSTEM:  ["✊  hold 2s → lock"],
}


# ══════════════════════════════════════════════════════════════════════════════
#  VOICE
# ══════════════════════════════════════════════════════════════════════════════
class Voice:
    def __init__(self):
        self._q    = deque(maxlen=2)
        self._lock = threading.Lock()
        if TTS_OK:
            threading.Thread(target=self._run, daemon=True).start()

    def say(self, t: str):
        if not TTS_OK or not t: return
        with self._lock: self._q.append(t)

    def _run(self):
        e = pyttsx3.init()
        e.setProperty("rate", 175); e.setProperty("volume", 0.80)
        while True:
            if self._q:
                with self._lock: t = self._q.popleft()
                try: e.say(t); e.runAndWait()
                except: pass
            else: time.sleep(0.03)

VOICE = Voice()


# ══════════════════════════════════════════════════════════════════════════════
#  FLOATING MODE OVERLAY  (draggable tkinter widget)
# ══════════════════════════════════════════════════════════════════════════════
class ModeOverlay:
    def __init__(self):
        self._mode   = "MOUSE"
        self._closed = False
        self._lock   = threading.Lock()
        self._root   = None
        self._label  = None
        self._dx = self._dy = 0
        if TK_OK:
            threading.Thread(target=self._run, daemon=True).start()

    def set_mode(self, m: Mode):
        with self._lock: self._mode = m.name

    def close(self):
        with self._lock: self._closed = True

    def _run(self):
        try:
            root = tk.Tk()
            root.title("GestureOS")
            root.overrideredirect(True)
            root.configure(bg="#04060a")
            root.geometry("+28+108")
            root.attributes("-topmost", True)
            try:
                root.attributes("-alpha", 0.93)
                root.attributes("-toolwindow", True)
            except: pass
            lbl = tk.Label(root, text="MODE // MOUSE", bg="#04060a", fg="#50ffd2",
                           font=("Courier New", 10, "bold"), padx=12, pady=5,
                           bd=1, relief="solid", highlightthickness=1,
                           highlightbackground="#50ffd2", cursor="fleur")
            lbl.pack()
            lbl.bind("<ButtonPress-1>", self._ds); lbl.bind("<B1-Motion>", self._dm)
            root.bind("<ButtonPress-1>", self._ds); root.bind("<B1-Motion>", self._dm)
            self._root = root; self._label = lbl
            root.after(100, self._tick)
            root.mainloop()
        except Exception as e:
            log.warning("Overlay: %s", e)

    def _ds(self, e):
        if self._root:
            self._dx = e.x_root - self._root.winfo_x()
            self._dy = e.y_root - self._root.winfo_y()

    def _dm(self, e):
        if self._root:
            self._root.geometry(f"+{e.x_root-self._dx}+{e.y_root-self._dy}")

    def _tick(self):
        if not self._root or not self._label: return
        with self._lock: mode, closed = self._mode, self._closed
        if closed: self._root.destroy(); return
        self._label.configure(text=f"MODE // {mode}")
        self._root.attributes("-topmost", True)
        self._root.after(120, self._tick)


# ══════════════════════════════════════════════════════════════════════════════
#  GEOMETRY HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def _d2(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)

def _ang(a, b, c) -> float:
    ab = np.array([a.x-b.x, a.y-b.y], float)
    cb = np.array([c.x-b.x, c.y-b.y], float)
    d  = np.linalg.norm(ab)*np.linalg.norm(cb) + 1e-9
    return math.degrees(math.acos(float(np.clip(np.dot(ab,cb)/d, -1, 1))))

_FMAP = {   # (mcp, pip, dip, tip)
    "I": ( 5,  6,  7,  8),
    "M": ( 9, 10, 11, 12),
    "R": (13, 14, 15, 16),
    "P": (17, 18, 19, 20),
}


# ══════════════════════════════════════════════════════════════════════════════
#  GESTURE RECOGNISER
#  ─────────────────────────────────────────────────────────────────────────
#  CRITICAL FIX — priority order now is:
#    1. THUMB_UP / THUMB_DOWN  (checked FIRST — before pinch)
#    2. PINCH                  (only when index is CURLED — new gate)
#    3. OPEN_PALM / FIST
#    4. ONE_UP / TWO_UP
#
#  Why this order matters:
#    When making 👍 (thumb up), all other fingers are curled.
#    A curled index finger can sit close to the thumb tip, making
#    dist(lm[4], lm[8]) small — exactly what the old PINCH check
#    triggered on, silently swallowing THUMB_UP before it could fire.
#    Moving thumb checks first eliminates this completely.
#
#  Hysteresis:
#    Each finger returns True / False / None.
#    None = ambiguous → keep previous state.
#    This removes flicker on partially bent fingers.
# ══════════════════════════════════════════════════════════════════════════════
class Recogniser:
    def __init__(self):
        self._st = {k: False for k in "TIMRP"}

    def run(self, hl) -> G:
        lm = hl.landmark
        ps = max(_d2(lm[0], lm[9]), 1e-6)   # palm size

        raw = {
            "T": self._thumb(lm, ps),
            "I": self._finger(lm, "I", ps),
            "M": self._finger(lm, "M", ps),
            "R": self._finger(lm, "R", ps),
            "P": self._finger(lm, "P", ps),
        }
        for k, v in raw.items():
            if v is not None: self._st[k] = v

        T = self._st["T"]; I = self._st["I"]
        M = self._st["M"]; R = self._st["R"]
        P = self._st["P"]
        n = T + I + M + R + P

        # ── 1. THUMB UP / DOWN  (MUST be before PINCH) ───────────────────────
        # When only the thumb is up and all fingers are curled,
        # check the y-chain direction for up vs down.
        if T and not I and not M and not R and not P:
            vert = abs(lm[4].y - lm[2].y) / ps
            if vert > 0.24:
                if lm[4].y < lm[3].y < lm[2].y: return G.THUMB_UP
                if lm[4].y > lm[3].y > lm[2].y: return G.THUMB_DOWN

        # ── 2. PINCH  (only when index is clearly curled) ────────────────────
        # Gate: index vertical must be NEGATIVE (tip BELOW pip) — truly curled.
        # This prevents THUMB_UP from ever being stolen by the pinch check.
        ti          = _d2(lm[4], lm[8]) / ps
        idx_vert    = (lm[6].y - lm[8].y) / ps   # (pip.y - tip.y) — negative when curled
        idx_curled  = idx_vert < C.pinch_idx_max  # True only when index clearly down

        if ti < C.pinch_r and idx_curled and not M and not R and not P:
            return G.PINCH

        # ── 3. FIST — direct detection overrides stale hysteresis ────────────
        if self._is_fist(lm, ps):
            for k in self._st: self._st[k] = False
            return G.FIST

        # ── 4. OPEN PALM ──────────────────────────────────────────────────────
        if n == 5: return G.OPEN_PALM

        # ── 5. FIST via count ─────────────────────────────────────────────────
        if n == 0: return G.FIST

        # ── 6. Finger-count gestures ──────────────────────────────────────────
        if I and not M and not R and not P: return G.ONE_UP
        if I and M and not R and not P:     return G.TWO_UP

        return G.NONE

    # ── internal helpers ──────────────────────────────────────────────────────

    def _finger(self, lm, k: str, ps: float) -> Optional[bool]:
        """
        Returns True (extended), False (curled), or None (ambiguous).
        Three conditions must ALL be true for "extended":
          • tip visibly above PIP
          • joint angle > threshold (not bent)
          • tip farther from wrist than PIP
        """
        mcp, pip, dip, tip = _FMAP[k]
        vert    = (lm[pip].y - lm[tip].y) / ps
        ang     = _ang(lm[mcp], lm[pip], lm[tip])
        tip_far = _d2(lm[0], lm[tip]) > _d2(lm[0], lm[pip])
        ext     = _d2(lm[mcp], lm[tip]) / ps

        if ang > C.ext_ang and tip_far and (vert > C.ext_k or ext > 0.94):
            return True                 # clearly extended
        if vert < C.curl_k or ang < C.curl_ang:
            return False                # clearly curled
        return None                     # ambiguous → keep previous

    def _thumb(self, lm, ps: float) -> Optional[bool]:
        """
        Thumb uses 2-of-3 voting on spread, tip-separation, and joint angle.
        This tolerates slight variations in thumb position.
        """
        votes = sum([
            _d2(lm[4], lm[5]) / ps > C.th_spr,    # spread from index MCP
            _d2(lm[4], lm[8]) / ps > C.th_tip,    # tip far from index tip
            _ang(lm[2], lm[3], lm[4]) > C.th_ang, # IP joint angle
        ])
        if votes >= 2: return True
        if votes == 0: return False
        return None

    def _is_fist(self, lm, ps: float) -> bool:
        """
        Direct fist detector — overrides stale hysteresis when all four
        fingers are clearly curled and thumb is folded across the palm.
        Uses a score-based approach per finger for robustness.
        """
        curled = sum(self._finger_score(lm, k, ps) for k in "IMRP")
        thumb_fold = (
            _d2(lm[4], lm[5]) / ps < 0.62 or
            _d2(lm[4], lm[9]) / ps < 0.90 or
            _ang(lm[2], lm[3], lm[4]) < 150
        )
        thumb_vert = abs(lm[4].y - lm[2].y) / ps > 0.36
        return curled >= 3 and thumb_fold and not thumb_vert

    def _finger_score(self, lm, k: str, ps: float) -> bool:
        mcp, pip, dip, tip = _FMAP[k]
        vert     = (lm[pip].y - lm[tip].y) / ps
        ang      = _ang(lm[mcp], lm[pip], lm[tip])
        ext      = _d2(lm[mcp], lm[tip]) / ps
        near_pal = _d2(lm[0], lm[tip]) < _d2(lm[0], lm[pip]) + 0.10*ps
        score    = sum([vert < 0.04, ang < 138, ext < 0.92, near_pal])
        return score >= 2

    def reset(self):
        for k in self._st: self._st[k] = False


# ══════════════════════════════════════════════════════════════════════════════
#  MOUSE SMOOTHER
# ══════════════════════════════════════════════════════════════════════════════
class Smoother:
    def __init__(self):
        self._x   = deque(maxlen=C.smooth_n)
        self._y   = deque(maxlen=C.smooth_n)
        self._prev: Optional[tuple] = None

    def smooth(self, rx: float, ry: float) -> tuple:
        sw, sh = pyautogui.size()
        rx = float(np.clip(0.5 + (rx-0.5)*C.gain, 0, 1))
        ry = float(np.clip(0.5 + (ry-0.5)*C.gain, 0, 1))
        self._x.append(int(rx*sw)); self._y.append(int(ry*sh))
        sx, sy = int(np.mean(self._x)), int(np.mean(self._y))
        if self._prev:
            ox, oy = self._prev
            if abs(sx-ox) < C.dead_px and abs(sy-oy) < C.dead_px:
                sx, sy = ox, oy
        self._prev = (sx, sy)
        return sx, sy

    def reset(self):
        self._x.clear(); self._y.clear(); self._prev = None


# ══════════════════════════════════════════════════════════════════════════════
#  ACTION EXECUTOR
# ══════════════════════════════════════════════════════════════════════════════
class Exec:
    def __init__(self):
        self._last: dict = {}
        self.dragging    = False

    def _ok(self, key: str, cd: float = None) -> bool:
        cd  = cd if cd is not None else C.action_cd
        now = time.time()
        if now - self._last.get(key, 0.0) >= cd:
            self._last[key] = now; return True
        return False

    def move(self, x: int, y: int):
        try: pyautogui.moveTo(x, y)
        except Exception as e: log.warning("moveTo: %s", e)

    def click(self) -> Optional[str]:
        if self._ok("click", 0.45):
            try: pyautogui.click(); return "Left Click"
            except Exception as e: log.warning("click: %s", e)

    def double_click(self) -> Optional[str]:
        if self._ok("dclick", 0.45):
            try: pyautogui.doubleClick(); return "Double Click"
            except Exception as e: log.warning("dclick: %s", e)

    def right_click(self) -> Optional[str]:
        if self._ok("rclick", 0.45):
            try: pyautogui.rightClick(); return "Right Click"
            except Exception as e: log.warning("rclick: %s", e)

    def drag_start(self) -> Optional[str]:
        if not self.dragging:
            try: pyautogui.mouseDown(); self.dragging = True; return "Drag ON"
            except Exception as e: log.warning("mouseDown: %s", e)

    def drag_stop(self) -> Optional[str]:
        if self.dragging:
            try: pyautogui.mouseUp(); self.dragging = False; return "Drag OFF"
            except Exception as e: log.warning("mouseUp: %s", e)

    def scroll_up(self) -> Optional[str]:
        """
        Fast repeating scroll up.
        Uses its own dedicated cooldown (scroll_cd) so it repeats
        quickly like a mouse wheel — completely independent of action_cd.
        """
        if self._ok("su", C.scroll_cd):
            try: pyautogui.scroll(C.scroll_n); return "Scroll Up"
            except Exception as e: log.warning("scroll_up: %s", e)

    def scroll_down(self) -> Optional[str]:
        """Same as scroll_up but downward."""
        if self._ok("sd", C.scroll_cd):
            try: pyautogui.scroll(-C.scroll_n); return "Scroll Down"
            except Exception as e: log.warning("scroll_down: %s", e)

    def play_pause(self) -> Optional[str]:
        if self._ok("pp"):
            try: pyautogui.press("playpause"); return "Play / Pause"
            except Exception as e: log.warning("playpause: %s", e)

    def vol_up(self) -> Optional[str]:
        if self._ok("vu", C.vol_cd):
            try: pyautogui.press("volumeup"); return "Volume Up"
            except Exception as e: log.warning("vol_up: %s", e)

    def vol_down(self) -> Optional[str]:
        if self._ok("vd", C.vol_cd):
            try: pyautogui.press("volumedown"); return "Volume Down"
            except Exception as e: log.warning("vol_down: %s", e)

    def next_track(self) -> Optional[str]:
        if self._ok("nt"):
            try: pyautogui.press("nexttrack"); return "Next Track"
            except Exception as e: log.warning("nexttrack: %s", e)

    def open_browser(self) -> Optional[str]:
        """
        Finds and launches the first available browser on the system.
        Tries Chrome → Edge → Firefox → Brave → Opera in order.
        Falls back to Python's webbrowser module if none are found.
        Works on Windows, macOS, and Linux.
        """
        if not self._ok("browser", 2.0): return None

        if sys.platform.startswith("win"):
            paths = [
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Mozilla Firefox\firefox.exe",
                r"C:\Program Files (x86)\Mozilla Firefox\firefox.exe",
                r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
                r"C:\Program Files\Opera\opera.exe",
            ]
            for p in paths:
                if os.path.exists(p):
                    try: subprocess.Popen([p]); return f"Browser opened"
                    except: continue

        elif sys.platform == "darwin":
            apps = [
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                "/Applications/Firefox.app/Contents/MacOS/firefox",
                "/Applications/Safari.app/Contents/MacOS/Safari",
                "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            ]
            for p in apps:
                if os.path.exists(p):
                    try: subprocess.Popen([p]); return "Browser opened"
                    except: continue

        else:  # Linux
            cmds = ["google-chrome", "google-chrome-stable", "chromium",
                    "chromium-browser", "microsoft-edge", "firefox",
                    "brave-browser", "opera", "epiphany-browser"]
            for cmd in cmds:
                if shutil.which(cmd):
                    try: subprocess.Popen([cmd]); return f"Browser opened"
                    except: continue

        # last resort
        try: webbrowser.open("https://www.google.com"); return "Browser opened"
        except: return "No browser found"

    def new_tab(self) -> Optional[str]:
        if self._ok("newtab"):
            try: pyautogui.hotkey("ctrl","t"); return "New Tab"
            except Exception as e: log.warning("new_tab: %s", e)

    def browser_back(self) -> Optional[str]:
        if self._ok("back"):
            try: pyautogui.hotkey("alt","left"); return "Browser Back"
            except Exception as e: log.warning("back: %s", e)

    def lock_pc(self) -> Optional[str]:
        if not self._ok("lock"): return None
        if self.dragging: self.drag_stop()
        if sys.platform.startswith("win"):
            try:
                import ctypes
                if ctypes.windll.user32.LockWorkStation(): return "Lock PC"
            except: pass
        try: pyautogui.hotkey("winleft","l"); return "Lock PC"
        except Exception as e: log.warning("lock: %s", e)


# ══════════════════════════════════════════════════════════════════════════════
#  NEON HAND SKELETON
# ══════════════════════════════════════════════════════════════════════════════
_CHAINS = [[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],[0,13,14,15,16],[0,17,18,19,20]]
_KNUCK  = [5,9,13,17,0,5]

def draw_hand(frame: np.ndarray, lm, fw: int, fh: int, col: tuple):
    """Neon skeleton: glow pass (thick, blended) + sharp lines + joint dots."""
    p = [(int(lm[i].x*fw), int(lm[i].y*fh)) for i in range(21)]

    # glow
    g = frame.copy()
    for ch in _CHAINS:
        for a,b in zip(ch,ch[1:]): cv2.line(g, p[a], p[b], col, 10, cv2.LINE_AA)
    for a,b in zip(_KNUCK,_KNUCK[1:]): cv2.line(g, p[a], p[b], col, 10, cv2.LINE_AA)
    cv2.addWeighted(g, 0.25, frame, 0.75, 0, frame)

    # sharp lines
    for ch in _CHAINS:
        for a,b in zip(ch,ch[1:]): cv2.line(frame, p[a], p[b], col, 2, cv2.LINE_AA)
    for a,b in zip(_KNUCK,_KNUCK[1:]): cv2.line(frame, p[a], p[b], col, 2, cv2.LINE_AA)

    # joint dots: glow halo + white core
    for i,pt in enumerate(p):
        r = 7 if i in (4,8,12,16,20) else 4
        cv2.circle(frame, pt, r+4, col,     -1, cv2.LINE_AA)
        cv2.circle(frame, pt, r,   C.WHITE, -1, cv2.LINE_AA)

    # double ring on index tip (cursor indicator)
    cv2.circle(frame, p[8], 12, col, 1, cv2.LINE_AA)
    cv2.circle(frame, p[8], 15, col, 1, cv2.LINE_AA)


def palm_c(lm, fw: int, fh: int) -> tuple:
    """Stable palm centroid: mean of wrist + 5 MCP joints."""
    ids = (0, 5, 9, 13, 17)
    return (int(np.mean([lm[i].x for i in ids])*fw),
            int(np.mean([lm[i].y for i in ids])*fh))


# ══════════════════════════════════════════════════════════════════════════════
#  ANIMATED DISC
# ══════════════════════════════════════════════════════════════════════════════
class Disc:
    def __init__(self):
        self._spin  = 0.0
        self._orbit = 0.0

    def draw(self, frame: np.ndarray, cx: int, cy: int,
             mode: Mode, hold: float, dragging: bool):
        col   = _MC[mode.name]
        t     = time.time()
        pulse = (math.sin(t*4.2)+1.0)*0.5
        self._spin  = (self._spin  + 4.0) % 360
        self._orbit = (self._orbit - 0.8) % 360

        # inner fill
        ov = frame.copy()
        cv2.circle(ov,(cx,cy),38,col,-1)
        cv2.addWeighted(ov,0.10,frame,0.90,0,frame)

        # breathing ring
        br = 52+int(pulse*10)
        lr = frame.copy()
        cv2.circle(lr,(cx,cy),br,col,1+int(pulse*2),cv2.LINE_AA)
        cv2.addWeighted(lr,0.50+pulse*0.25,frame,1-(0.50+pulse*0.25),0,frame)

        # spinning dashes
        for i in range(12):
            a = self._spin + i*30
            cv2.ellipse(frame,(cx,cy),(72,72),0,a,a+16,col,2,cv2.LINE_AA)

        # slow orbit nodes
        for i in range(8):
            a  = math.radians(self._orbit+i*45)
            cv2.circle(frame,(int(cx+58*math.cos(a)),int(cy+58*math.sin(a))),3,col,-1,cv2.LINE_AA)

        # hold arc (amber)
        if hold > 0.01:
            cv2.ellipse(frame,(cx,cy),(88,88),-90,0,int(360*hold),C.AMBER,4,cv2.LINE_AA)
            cv2.putText(frame,f"{int(hold*100)}%",(cx-14,cy+6),
                        cv2.FONT_HERSHEY_SIMPLEX,0.42,C.AMBER,1,cv2.LINE_AA)

        # drag dots (rotating squares)
        if dragging:
            for i in range(8):
                a  = math.radians(self._spin*0.5+i*45)
                px = int(cx+46*math.cos(a)); py = int(cy+46*math.sin(a))
                cv2.rectangle(frame,(px-3,py-3),(px+3,py+3),col,-1)

        # centre crosshair
        cv2.line(frame,(cx-10,cy),(cx+10,cy),col,1,cv2.LINE_AA)
        cv2.line(frame,(cx,cy-10),(cx,cy+10),col,1,cv2.LINE_AA)
        cv2.circle(frame,(cx,cy),5,C.WHITE,-1,cv2.LINE_AA)
        cv2.circle(frame,(cx,cy),9,col,1,cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
#  SCI-FI HUD
# ══════════════════════════════════════════════════════════════════════════════
class HUD:
    F  = cv2.FONT_HERSHEY_SIMPLEX
    FM = cv2.FONT_HERSHEY_DUPLEX

    def __init__(self):
        self._radar = 0.0
        self._grid  = None
        self._gsz   = (0,0)

    def _bg(self, h, w):
        if self._grid is None or self._gsz != (h,w):
            g = np.zeros((h,w,3), np.uint8)
            g[::3] = (5,9,6)
            for gy in range(0,h,20):
                for gx in range(0,w,20):
                    cv2.circle(g,(gx,gy),1,(0,28,18),-1)
            self._grid = g; self._gsz = (h,w)
        return self._grid

    @staticmethod
    def _brk(f,x,y,sz,col,fx=False,fy=False):
        sx=-1 if fx else 1; sy=-1 if fy else 1
        cv2.line(f,(x,y),(x+sx*sz,y),col,2,cv2.LINE_AA)
        cv2.line(f,(x,y),(x,y+sy*sz),col,2,cv2.LINE_AA)

    def _radar_draw(self, f, cx, cy, r, col):
        self._radar = (self._radar+2.2)%360
        cv2.circle(f,(cx,cy),r,col,1,cv2.LINE_AA)
        cv2.circle(f,(cx,cy),r//2,col,1,cv2.LINE_AA)
        cv2.line(f,(cx-r,cy),(cx+r,cy),col,1,cv2.LINE_AA)
        cv2.line(f,(cx,cy-r),(cx,cy+r),col,1,cv2.LINE_AA)
        a  = math.radians(self._radar)
        ex = int(cx+r*math.cos(a)); ey = int(cy+r*math.sin(a))
        cv2.line(f,(cx,cy),(ex,ey),col,2,cv2.LINE_AA)
        for i in range(24):
            fa = self._radar-i*2.5
            fr = math.radians(fa)
            px = int(cx+r*math.cos(fr)); py = int(cy+r*math.sin(fr))
            al = max(0,int(160*(1-i/24)))
            cv2.circle(f,(px,py),1,tuple(int(v*al/255) for v in col),-1)

    def draw(self, frame: np.ndarray, mode: Mode, gesture: G,
             last: str, age: float, fps: float, hold: float,
             dragging: bool) -> np.ndarray:
        h, w = frame.shape[:2]
        col  = _MC[mode.name]

        # background texture
        cv2.addWeighted(self._bg(h,w), 0.16, frame, 1.0, 0, frame)

        # panels
        ov = frame.copy()
        cv2.rectangle(ov,(0,0),(w,96),C.BLACK,-1)
        cv2.rectangle(ov,(0,h-48),(w,h),C.BLACK,-1)
        cv2.addWeighted(ov,0.72,frame,0.28,0,frame)

        cv2.line(frame,(0,96),(w,96),col,1,cv2.LINE_AA)
        cv2.line(frame,(0,h-48),(w,h-48),col,1,cv2.LINE_AA)

        # corner brackets
        for fx,fy,bx,by in [(False,False,8,4),(True,False,w-8,4),
                             (False,True,8,h-4),(True,True,w-8,h-4)]:
            self._brk(frame,bx,by,26,col,fx,fy)

        # title
        cv2.putText(frame,"GestureOS",(44,34),self.FM,0.70,col,1,cv2.LINE_AA)
        cv2.line(frame,(44,40),(230,40),col,1,cv2.LINE_AA)

        # mode badge
        mt = f"  {mode.name}  "
        (mw,mh),_ = cv2.getTextSize(mt,self.FM,0.62,2)
        bx1,by1 = 44,48; bx2,by2 = bx1+mw, by1+mh+12
        ov2 = frame.copy()
        cv2.rectangle(ov2,(bx1,by1),(bx2,by2),col,-1)
        cv2.addWeighted(ov2,0.22,frame,0.78,0,frame)
        cv2.rectangle(frame,(bx1,by1),(bx2,by2),col,1,cv2.LINE_AA)
        cv2.putText(frame,mt,(bx1+2,by2-4),self.FM,0.62,C.WHITE,2,cv2.LINE_AA)

        # gesture
        cv2.putText(frame,gesture.value.upper(),(bx2+16,by2-4),
                    self.F,0.50,C.WHITE,1,cv2.LINE_AA)

        # drag badge
        if dragging:
            cv2.putText(frame,"◉ DRAG ACTIVE",(bx2+220,by2-4),
                        self.F,0.48,col,2,cv2.LINE_AA)

        # FPS
        cv2.putText(frame,f"{fps:05.1f} FPS",(w-152,32),self.F,0.44,col,1,cv2.LINE_AA)

        # radar
        self._radar_draw(frame,w-54,54,34,col)

        # last action
        if last and age < 2.0:
            al  = max(0.0,1.0-age/2.0)
            ac  = tuple(int(v*al) for v in col)
            atx = f">>  {last.upper()}"
            (aw,_),_ = cv2.getTextSize(atx,self.F,0.56,2)
            cv2.putText(frame,atx,(w-aw-14,72),self.F,0.56,ac,2,cv2.LINE_AA)

        # hold progress text
        if hold > 0.05:
            htx = f"HOLD  {int(hold*100)}%"
            (hw2,_),_ = cv2.getTextSize(htx,self.F,0.48,1)
            cv2.putText(frame,htx,(w//2-hw2//2,h-54),self.F,0.48,C.AMBER,1,cv2.LINE_AA)

        # cheat-sheet
        sheet = _SHEET[mode]
        px = w-210
        ov3 = frame.copy()
        cv2.rectangle(ov3,(px-8,100),(w-8,100+len(sheet)*22+10),C.BLACK,-1)
        cv2.addWeighted(ov3,0.55,frame,0.45,0,frame)
        cv2.rectangle(frame,(px-8,100),(w-8,100+len(sheet)*22+10),col,1,cv2.LINE_AA)
        for i,ln in enumerate(sheet):
            cv2.putText(frame,ln,(px,118+i*22),self.F,0.37,C.WHITE,1,cv2.LINE_AA)

        # left mode strip
        sh2 = (h-96-48)//len(_MODES)
        for i,m in enumerate(_MODES):
            y0 = 96+i*sh2
            c  = _MC[m.name] if m==mode else C.DIM
            cv2.rectangle(frame,(0,y0+2),(5,y0+sh2-2),c,-1)
            cv2.putText(frame,m.name[:3],(8,y0+sh2//2+5),self.F,0.28,c,1,cv2.LINE_AA)

        # bottom hint
        cv2.putText(frame,
            "Open Palm 1s = switch mode   |   Open Palm 3s = exit   |   Q = quit",
            (14,h-14),self.F,0.37,C.DIM,1,cv2.LINE_AA)

        return frame


# ══════════════════════════════════════════════════════════════════════════════
#  EXIT SIGNAL
# ══════════════════════════════════════════════════════════════════════════════
class _Exit(Exception): pass


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════
class GestureOS:
    """
    Per-frame pipeline:
      1  Flip + MediaPipe
      2  Draw neon skeleton
      3  Recognise gesture (hysteresis)
      4  Update hold timer
      5  OPEN_PALM → mode switch or exit
      6  Mode-specific handler
         MOUSE:   ONE_UP=cursor, FIST=drag, TWO_UP=click, PINCH=right-click,
                  THUMB_UP=scroll_up, THUMB_DOWN=scroll_down
         MEDIA:   FIST=play/pause, THUMB=volume, ONE_UP=next
         BROWSER: ONE_UP=open browser, TWO_UP=new tab, FIST=back
         SYSTEM:  FIST held 2s = lock
      7  Draw disc + HUD

    DRAG IMPLEMENTATION:
      When FIST is detected in MOUSE mode:
        • mouseDown() is called immediately
        • cursor position tracks PALM CENTRE (not index tip — that's hidden in fist)
        • the smoother is fed palm centre coords so movement is fluid
        • mouseUp() fires the moment the gesture changes away from FIST

    SCROLL IMPLEMENTATION:
      THUMB_UP/DOWN use a dedicated scroll_cd cooldown (0.10s) so they
      repeat ~10 times/second like a physical scroll wheel.
      Cursor is NOT updated during scroll gestures so the pointer stays
      on the target element while scrolling.
    """

    def __init__(self):
        log.info("GestureOS v8 starting …")
        self._mp    = mp.solutions.hands
        self._hands = self._mp.Hands(
            static_image_mode=False, max_num_hands=1, model_complexity=1,
            min_detection_confidence=C.det, min_tracking_confidence=C.trk,
        )
        self.rec     = Recogniser()
        self.sm      = Smoother()
        self.ex      = Exec()
        self.hud     = HUD()
        self.disc    = Disc()
        self.overlay = ModeOverlay()

        self.mode        = Mode.MOUSE
        self._last       = ""
        self._last_t     = 0.0
        self._fps        = 0.0
        self._pt         = time.time()

        # unified hold state
        self._hold_g     = G.NONE   # gesture currently being held
        self._hold_t0    = 0.0      # when it started
        self._hold_fired = False    # action fired this hold cycle

        self.overlay.set_mode(self.mode)

    # ──────────────────────────────────────────────────────────────────────────
    def run(self):
        cap = cv2.VideoCapture(C.cam)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  C.cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.cam_h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # minimise latency

        if not cap.isOpened():
            log.error("Camera %d not found. Change Cfg.cam", C.cam)
            self.overlay.close(); return

        log.info("Ready. Press Q to quit.")
        VOICE.say(f"Ready. Mode {self.mode.name}")

        try:
            while True:
                ok, frame = cap.read()
                if not ok: time.sleep(0.02); continue
                try:
                    frame = self._frame(frame)
                except _Exit:
                    break
                except Exception as e:
                    log.warning("Frame error (recovered): %s", e)
                    self._reset(); continue
                cv2.imshow("GestureOS  —  Q to quit", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"): break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.ex.drag_stop()
            self._hands.close()
            self.overlay.close()
            VOICE.say("Goodbye.")
            time.sleep(0.4)
            log.info("GestureOS stopped.")

    # ──────────────────────────────────────────────────────────────────────────
    def _frame(self, frame: np.ndarray) -> np.ndarray:
        now = time.time()
        self._fps = self._fps*0.90 + (1.0/max(now-self._pt,1e-6))*0.10
        self._pt  = now

        if C.flip: frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self._hands.process(rgb)

        gesture = G.NONE
        hold    = 0.0
        pcx, pcy = fw//2, fh//2

        if res.multi_hand_landmarks:
            hl  = res.multi_hand_landmarks[0]
            lm  = hl.landmark

            # neon skeleton in mode colour
            draw_hand(frame, lm, fw, fh, _MC[self.mode.name])
            pcx, pcy = palm_c(lm, fw, fh)

            gesture = self.rec.run(hl)
            hold    = self._hold_tick(gesture)
            log.debug("G=%-14s  M=%s  hold=%.2f", gesture.name, self.mode.name, hold)

            if gesture == G.OPEN_PALM:
                self._palm_handler()
            else:
                if   self.mode == Mode.MOUSE:   self._mouse(gesture, lm, pcx, pcy, fw, fh)
                elif self.mode == Mode.MEDIA:   self._media(gesture)
                elif self.mode == Mode.BROWSER: self._browser(gesture)
                elif self.mode == Mode.SYSTEM:  self._system(gesture)
        else:
            self._reset()

        self.disc.draw(frame, pcx, pcy, self.mode, hold, self.ex.dragging)
        return self.hud.draw(frame, self.mode, gesture,
                             self._last, time.time()-self._last_t,
                             self._fps, hold, self.ex.dragging)

    # ── hold timer ────────────────────────────────────────────────────────────
    def _hold_tick(self, g: G) -> float:
        """
        Tracks hold duration for the current gesture.
        On gesture CHANGE: if previous was TWO_UP and held at least click_hold,
        fire a click on release (click-on-release pattern feels natural).
        Returns progress 0-1 normalised to exit_hold (longest threshold).
        """
        now = time.time()
        if g != self._hold_g:
            # fire click-on-release for TWO_UP
            if (self._hold_g == G.TWO_UP
                    and self.mode == Mode.MOUSE
                    and not self._hold_fired
                    and now - self._hold_t0 >= C.click_hold):
                self._save(self.ex.click())
            self._hold_g     = g
            self._hold_t0    = now
            self._hold_fired = False
        if g == G.NONE: return 0.0
        return min((now - self._hold_t0) / C.exit_hold, 1.0)

    def _held(self, secs: float) -> bool:
        return time.time() - self._hold_t0 >= secs

    # ── OPEN_PALM: mode switch or exit ────────────────────────────────────────
    def _palm_handler(self):
        self._save(self.ex.drag_stop())   # always release drag on open palm
        if self._held(C.exit_hold):
            VOICE.say("Exiting"); raise _Exit()
        if self._held(C.mode_hold) and not self._hold_fired:
            self._hold_fired = True
            idx = _MODES.index(self.mode)
            self.mode = _MODES[(idx+1) % len(_MODES)]
            self.overlay.set_mode(self.mode)
            msg = f"Mode {self.mode.name}"
            self._save(msg); VOICE.say(msg)
            log.info("Mode → %s", self.mode.name)

    # ── MOUSE MODE ────────────────────────────────────────────────────────────
    def _mouse(self, g: G, lm, pcx: int, pcy: int, fw: int, fh: int):
        """
        ONE_UP   → cursor tracks index tip (lm[8])
        FIST     → DRAG: cursor tracks palm centre; mouseDown on start
        TWO_UP   → click fired on release; double-click if held > dclick_hold
        PINCH    → right-click (fired once per hold)
        THUMB_UP → scroll up (fast repeat, cursor NOT updated)
        THUMB_DN → scroll down (fast repeat, cursor NOT updated)

        The key insight for DRAG:
          During a fist, lm[8] (index tip) is curled inside the hand —
          its position is unreliable for cursor tracking.
          We use palm_centre coordinates instead, which stay stable
          and track the whole hand's movement accurately.
        """
        if g == G.ONE_UP:
            self._save(self.ex.drag_stop())
            sx, sy = self.sm.smooth(lm[8].x, lm[8].y)
            self.ex.move(sx, sy)

        elif g == G.FIST:
            # Use palm centre for drag movement (index tip is hidden in fist)
            # Normalise palm centre to 0-1 range
            pcx_n = np.mean([lm[i].x for i in (0,5,9,13,17)])
            pcy_n = np.mean([lm[i].y for i in (0,5,9,13,17)])
            sx, sy = self.sm.smooth(float(pcx_n), float(pcy_n))
            self.ex.move(sx, sy)
            self._save(self.ex.drag_start())

        elif g == G.TWO_UP:
            self._save(self.ex.drag_stop())
            if self._held(C.dclick_hold) and not self._hold_fired:
                self._hold_fired = True
                self._save(self.ex.double_click())
            # single click fired on release (in _hold_tick)

        elif g == G.PINCH:
            self._save(self.ex.drag_stop())
            if self._held(0.15) and not self._hold_fired:
                self._hold_fired = True
                self._save(self.ex.right_click())

        elif g == G.THUMB_UP:
            # Do NOT move cursor during scroll — keeps pointer on target
            self._save(self.ex.drag_stop())
            self._save(self.ex.scroll_up())

        elif g == G.THUMB_DOWN:
            # Do NOT move cursor during scroll — keeps pointer on target
            self._save(self.ex.drag_stop())
            self._save(self.ex.scroll_down())

        else:
            self._save(self.ex.drag_stop())

    # ── MEDIA MODE ────────────────────────────────────────────────────────────
    def _media(self, g: G):
        self._save(self.ex.drag_stop())
        if g == G.FIST and self._held(0.30) and not self._hold_fired:
            self._hold_fired = True; self._save(self.ex.play_pause())
        elif g == G.THUMB_UP:
            self._save(self.ex.vol_up())
        elif g == G.THUMB_DOWN:
            self._save(self.ex.vol_down())
        elif g == G.ONE_UP and self._held(0.30) and not self._hold_fired:
            self._hold_fired = True; self._save(self.ex.next_track())

    # ── BROWSER MODE ──────────────────────────────────────────────────────────
    def _browser(self, g: G):
        self._save(self.ex.drag_stop())
        if g == G.ONE_UP and self._held(0.35) and not self._hold_fired:
            self._hold_fired = True; self._save(self.ex.open_browser())
        elif g == G.TWO_UP and self._held(0.30) and not self._hold_fired:
            self._hold_fired = True; self._save(self.ex.new_tab())
        elif g == G.FIST and self._held(0.30) and not self._hold_fired:
            self._hold_fired = True; self._save(self.ex.browser_back())

    # ── SYSTEM MODE ───────────────────────────────────────────────────────────
    def _system(self, g: G):
        self._save(self.ex.drag_stop())
        if g == G.FIST and self._held(C.lock_hold) and not self._hold_fired:
            self._hold_fired = True
            self._save(self.ex.lock_pc())
            VOICE.say("Locking computer")

    # ── helpers ───────────────────────────────────────────────────────────────
    def _save(self, label: Optional[str]):
        if label:
            self._last = label; self._last_t = time.time()
            log.info("→ %s", label)

    def _reset(self):
        """Called when hand is lost — restores all state cleanly."""
        self._save(self.ex.drag_stop())
        self.sm.reset()
        self.rec.reset()
        self._hold_g     = G.NONE
        self._hold_t0    = 0.0
        self._hold_fired = False


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = GestureOS()
    try:
        app.run()
    except KeyboardInterrupt:
        log.info("Quit.")