"""帧采集抽象：**最新帧单槽** + 三种来源（窗口 / adb / 流）。

借鉴 KataCR 的采集隔离思路：采集端只负责产出**最新一帧**，上层按需取用、旧帧自动丢弃，
避免帧在队列里堆积导致延迟与内存增长。

来源：

* :class:`WindowSource` —— Windows GDI BitBlt 抓 QtScrcpy 投屏窗口（最快，~6ms/帧）；
* :class:`AdbSource` —— ``adb screencap``（慢，~1.3s/帧，兜底）；
* :class:`StreamSource` —— ``screenrecord`` H.264 流 + PyAV（后台线程，~30fps）。

统一约定：``latest()`` 返回 **RGB、已降采样** 的 ``numpy`` 帧（默认 :data:`PERCEPTION_SIZE`），
或 ``None``。GDI 缓冲**复用**，不再每帧分配 ~10MB。
"""

from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes

import numpy as np
from loguru import logger

from ..geometry import DEVICE_SIZE, PERCEPTION_SIZE

# ====================================================================== 工具
def to_rgb(frame):
    """PIL Image / ndarray -> 连续 RGB ndarray（失败返回 None）。"""
    if frame is None:
        return None
    try:
        if hasattr(frame, "convert"):          # PIL Image
            frame = np.asarray(frame.convert("RGB"))
        arr = np.asarray(frame)
        if arr.ndim == 3 and arr.shape[2] == 4:  # BGRA（mss）-> RGB
            arr = arr[:, :, [2, 1, 0]]
        if arr.ndim != 3 or arr.shape[2] != 3:
            return None
        return np.ascontiguousarray(arr)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[采集] 帧转换失败：{e}")
        return None


def resize_rgb(frame, size: tuple[int, int]):
    """把 RGB 帧缩放到 ``size=(w,h)``；尺寸相同则原样返回。"""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if (w, h) == tuple(size):
        return frame
    from PIL import Image

    return np.asarray(Image.fromarray(frame).resize(size, Image.BILINEAR))


# ====================================================================== GDI 采集
class _BMIH(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


def find_window(title_prefix: str) -> int:
    """按标题前缀找窗口，优先可见的、面积最大的；找不到返回 0。"""
    user32 = ctypes.windll.user32
    visible: list[tuple[int, int]] = []
    hidden: list[tuple[int, int]] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        n = user32.GetWindowTextLengthW(hwnd)
        if n:
            b = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, b, n + 1)
            if b.value.startswith(title_prefix):
                cr = wintypes.RECT()
                user32.GetClientRect(hwnd, ctypes.byref(cr))
                area = cr.right * cr.bottom
                if area > 0:
                    (visible if user32.IsWindowVisible(hwnd) else hidden).append((area, hwnd))
        return True

    user32.EnumWindows(cb, 0)
    if visible:
        return max(visible)[1]
    if hidden:
        return max(hidden)[1]
    return 0


class GdiCapture:
    """GDI BitBlt 采集；**复用** DC / Bitmap / 缓冲区，按窗口尺寸自动重建。"""

    def __init__(self, title_prefix: str = "Phone-"):
        self.title_prefix = title_prefix
        self.hwnd = 0
        self._w = self._h = 0
        self._hwndDC = self._mfcDC = self._bmp = self._old = None
        self._buf = None
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    def _ensure_window(self) -> bool:
        user32 = ctypes.windll.user32
        if self.hwnd and user32.IsWindow(self.hwnd):
            return True
        self.hwnd = find_window(self.title_prefix)
        if self.hwnd:
            logger.info(f"[窗口] 已绑定 {self.title_prefix}* hwnd={self.hwnd}")
        return bool(self.hwnd)

    def _release_buffers(self) -> None:
        gdi32 = ctypes.windll.gdi32
        user32 = ctypes.windll.user32
        try:
            if self._mfcDC and self._old:
                gdi32.SelectObject(self._mfcDC, self._old)
            if self._bmp:
                gdi32.DeleteObject(self._bmp)
            if self._mfcDC:
                gdi32.DeleteDC(self._mfcDC)
            if self._hwndDC and self.hwnd:
                user32.ReleaseDC(self.hwnd, self._hwndDC)
        except Exception:
            pass
        self._hwndDC = self._mfcDC = self._bmp = self._old = None
        self._buf = None
        self._w = self._h = 0

    def _ensure_buffers(self, w: int, h: int) -> None:
        if self._mfcDC and self._w == w and self._h == h:
            return
        self._release_buffers()
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        self._hwndDC = user32.GetDC(self.hwnd)
        self._mfcDC = gdi32.CreateCompatibleDC(self._hwndDC)
        self._bmp = gdi32.CreateCompatibleBitmap(self._hwndDC, w, h)
        self._old = gdi32.SelectObject(self._mfcDC, self._bmp)
        self._buf = ctypes.create_string_buffer(w * h * 4)
        self._w, self._h = w, h

    def grab(self):
        """抓取窗口客户区，返回 RGB numpy（失败 None）。缓冲复用，无每帧分配。"""
        if not self._ensure_window():
            return None
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        cr = wintypes.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(cr))
        w, h = cr.right, cr.bottom
        if w <= 0 or h <= 0:
            return None
        self._ensure_buffers(w, h)
        bmi = _BMIH()
        bmi.biSize = ctypes.sizeof(_BMIH)
        bmi.biWidth = w
        bmi.biHeight = -h
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        gdi32.BitBlt(self._mfcDC, 0, 0, w, h, self._hwndDC, 0, 0, 0x00CC0020)  # SRCCOPY
        gdi32.GetDIBits(self._mfcDC, self._bmp, 0, h, self._buf, ctypes.byref(bmi), 0)
        arr = np.frombuffer(self._buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        return arr[:, :, ::-1].copy()  # BGR -> RGB

    def close(self) -> None:
        self._release_buffers()
        self.hwnd = 0


# ====================================================================== 最新帧单槽
class LatestFrameSlot:
    """线程安全的「最新帧」单槽：只保留最后一帧，旧帧被覆盖丢弃。"""

    def __init__(self):
        self._frame = None
        self._lock = threading.Lock()
        self.seq = 0

    def put(self, frame) -> None:
        with self._lock:
            self._frame = frame
            self.seq += 1

    def get(self):
        with self._lock:
            return self._frame

    def clear(self) -> None:
        with self._lock:
            self._frame = None


# ====================================================================== 来源
class FrameSource:
    name = "base"

    def open(self) -> None:
        return None

    def latest(self):
        raise NotImplementedError

    def close(self) -> None:
        return None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()


class WindowSource(FrameSource):
    """抓 QtScrcpy 投屏窗口（GDI），降采样到 ``out_size``。"""

    name = "window"

    def __init__(self, title_prefix: str = "Phone-",
                 out_size: tuple[int, int] = PERCEPTION_SIZE,
                 device_size: tuple[int, int] = DEVICE_SIZE):
        self.title_prefix = title_prefix
        self.out_size = tuple(out_size)
        self.device_size = tuple(device_size)
        self._gdi = GdiCapture(title_prefix)

    def latest(self):
        return resize_rgb(self._gdi.grab(), self.out_size)

    def close(self) -> None:
        self._gdi.close()


class AdbSource(FrameSource):
    """``adb screencap`` 逐帧截图（慢，兜底）。"""

    name = "adb"

    def __init__(self, adb=None, adb_path: str = "", serial: str = "",
                 out_size: tuple[int, int] = PERCEPTION_SIZE,
                 device_size: tuple[int, int] = DEVICE_SIZE):
        if adb is None:
            from ..adb import AdbClient

            adb = AdbClient(adb_path, serial)
        self.adb = adb
        self.out_size = tuple(out_size)
        self.device_size = tuple(device_size)

    def latest(self):
        if self.adb is None:
            return None
        return resize_rgb(to_rgb(self.adb.screencap()), self.out_size)


class StreamSource(FrameSource):
    """``screenrecord`` H.264 流 + PyAV（后台线程，最新帧）。"""

    name = "stream"

    def __init__(self, adb=None, adb_path: str = "", serial: str = "",
                 device_size: tuple[int, int] = DEVICE_SIZE,
                 out_size: tuple[int, int] = PERCEPTION_SIZE,
                 stream_scale: float = 0.5, bit_rate: str = "4M"):
        from ..vision.screenrecord import ScreenrecordCapture

        if adb is not None:
            adb_path = adb_path or getattr(adb, "adb_path", "")
            serial = serial or getattr(adb, "serial", "") or ((adb.devices() or [""])[0])
        scale = min(1.0, max(0.1, float(stream_scale)))
        sw = max(2, int(device_size[0] * scale) // 2 * 2)
        sh = max(2, int(device_size[1] * scale) // 2 * 2)
        self._cap = ScreenrecordCapture(adb_path, serial, sw, sh,
                                        out_size=tuple(out_size), bit_rate=bit_rate)

    def open(self) -> None:
        self._cap.start()

    def latest(self):
        return to_rgb(self._cap.latest())

    def close(self) -> None:
        self._cap.stop()


def build_source(cr_cfg) -> FrameSource | None:
    """按 ``clash_royale`` 配置构建采集来源；``manual``/未知返回 None。"""
    src = getattr(cr_cfg, "state_source", "manual")
    title = getattr(cr_cfg, "window_title", "Phone-")
    dev = (getattr(cr_cfg, "device_width", DEVICE_SIZE[0]),
           getattr(cr_cfg, "device_height", DEVICE_SIZE[1]))
    out = tuple(getattr(cr_cfg, "perception_size", None) or PERCEPTION_SIZE)

    if src == "window":
        return WindowSource(title, out_size=out, device_size=dev)
    if src == "stream":
        from ..adb import AdbClient

        adb = AdbClient(getattr(cr_cfg, "adb_path", ""), getattr(cr_cfg, "serial", ""))
        return StreamSource(adb=adb, device_size=dev, out_size=out,
                            stream_scale=getattr(cr_cfg, "stream_scale", 0.5))
    if src == "adb":
        from ..adb import AdbClient

        adb = AdbClient(getattr(cr_cfg, "adb_path", ""), getattr(cr_cfg, "serial", ""))
        return AdbSource(adb=adb, out_size=out, device_size=dev)
    return None
