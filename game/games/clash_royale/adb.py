"""adb 客户端：手机端游戏（QtScrcpy/scrcpy 投屏）的截图与输入。

只做四件事：列设备、截图（返回 numpy）、点击/拖拽、按键。
坐标都是**设备像素**（例如 1080×2400）。

adb 路径查找顺序：显式配置 → 环境变量 ``ADB_PATH`` → PATH → 项目内 QtScrcpy 目录。

用法::

    adb = AdbClient()
    print(adb.devices())
    frame = adb.screencap()             # numpy RGB
    adb.swipe(120, 2200, 540, 1200, 150)  # 从手牌拖到竞技场
"""

from __future__ import annotations

import os
import shutil
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[3]  # bink/


class AdbClient:
    def __init__(self, adb_path: str = "", serial: str = ""):
        self.adb_path = adb_path or self._find_adb()
        self.serial = serial
        self._warned = False
        self._res_cache: tuple[int, int] | None = None

    # ------------------------------------------------------------------ 查找
    @staticmethod
    def _find_adb() -> str:
        env = os.environ.get("ADB_PATH")
        if env and Path(env).exists():
            return env
        which = shutil.which("adb")
        if which:
            return which
        # 常见位置：项目内的 QtScrcpy / platform-tools
        candidates: list[Path] = []
        for base in (ROOT, ROOT.parent):
            qts = base / "qtscrcpy"
            if qts.exists():
                candidates += sorted(qts.glob("**/adb.exe"))
            pt = base / "platform-tools" / "adb.exe"
            if pt.exists():
                candidates.append(pt)
        if candidates:
            return str(candidates[0])
        return "adb"  # 交给系统 PATH 报错

    def _cmd(self, *args: str) -> list[str]:
        cmd = [self.adb_path]
        if self.serial:
            cmd += ["-s", self.serial]
        cmd += list(args)
        return cmd

    # ------------------------------------------------------------------ 设备
    def devices(self) -> list[str]:
        out = self._run(["devices"])
        serials = []
        for line in out.splitlines()[1:]:
            line = line.strip()
            if line and "\tdevice" in line:
                serials.append(line.split("\t")[0])
        return serials

    def _run(self, args: list[str], timeout: float = 10.0) -> str:
        try:
            r = subprocess.run(self._cmd(*args), capture_output=True, text=True,
                               timeout=timeout, errors="ignore")
            return r.stdout or ""
        except Exception as e:  # noqa: BLE001
            if not self._warned:
                logger.warning(f"[adb] 命令失败：{e}")
                self._warned = True
            return ""

    def shell(self, *args: str, timeout: float = 10.0) -> str:
        return self._run(["shell", *args], timeout=timeout)

    # ------------------------------------------------------------------ 截图
    def screencap(self, timeout: float = 15.0) -> np.ndarray | None:
        """截屏，返回 RGB numpy 数组（失败返回 None）。"""
        try:
            r = subprocess.run(self._cmd("exec-out", "screencap", "-p"),
                               capture_output=True, timeout=timeout)
            if r.returncode != 0 or not r.stdout:
                return None
            from PIL import Image

            im = Image.open(BytesIO(r.stdout)).convert("RGB")
            return np.asarray(im)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[adb] 截图失败：{e}")
            return None

    def screencap_to_file(self, path: str | Path, timeout: float = 15.0) -> bool:
        frame = self.screencap(timeout=timeout)
        if frame is None:
            return False
        from PIL import Image

        Image.fromarray(frame).save(path)
        return True

    # ------------------------------------------------------------------ 输入
    def tap(self, x: int, y: int) -> None:
        self.shell("input", "tap", str(int(x)), str(int(y)))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 150) -> None:
        self.shell("input", "swipe", str(int(x1)), str(int(y1)),
                   str(int(x2)), str(int(y2)), str(int(duration_ms)))

    def keyevent(self, code: int | str) -> None:
        self.shell("input", "keyevent", str(code))

    def back(self) -> None:
        """系统返回键（keyevent 4）。"""
        self.keyevent(4)

    def long_press(self, x: int, y: int, duration_ms: int = 600) -> None:
        """长按：同点 swipe。"""
        self.shell("input", "swipe", str(int(x)), str(int(y)),
                   str(int(x)), str(int(y)), str(int(duration_ms)))

    def _bounds(self) -> tuple[int, int]:
        # 缓存分辨率：否则每次 scroll/fling 都要起一个 adb 进程跑 `wm size`。
        if self._res_cache is not None:
            return self._res_cache
        try:
            res = self.resolution()
            if res:
                self._res_cache = res
                return res
        except Exception:
            pass
        return 1080, 2400

    def swipe_dir(self, direction: str, distance: float = 0.4,
                  center: tuple[float, float] | None = None,
                  duration_ms: int = 300) -> None:
        """按方向滑动一段距离（``distance`` 是屏高的比例）。方向=手指移动方向。"""
        w, h = self._bounds()
        cx = int((center[0] if center else 0.5) * w)
        cy = int((center[1] if center else 0.5) * h)
        d = max(1, int(distance * h))
        dx = {"left": -d, "right": d}.get(direction, 0)
        dy = {"up": -d, "down": d}.get(direction, 0)
        x1, y1 = cx - dx // 2, cy - dy // 2
        x2, y2 = cx + dx // 2, cy + dy // 2
        self.swipe(max(1, x1), max(1, y1), min(w - 1, x2), min(h - 1, y2), duration_ms)

    def scroll(self, direction: str, distance: float = 0.4,
               center: tuple[float, float] | None = None) -> None:
        self.swipe_dir(direction, distance, center, duration_ms=320)

    def fling(self, direction: str, distance: float = 0.5,
              center: tuple[float, float] | None = None) -> None:
        self.swipe_dir(direction, distance, center, duration_ms=70)

    def resolution(self) -> tuple[int, int] | None:
        out = self.shell("wm", "size")
        for line in out.splitlines():
            if ":" in line:
                size = line.split(":")[-1].strip()
                if "x" in size:
                    w, h = size.split("x")
                    return int(w), int(h)
        return None


if __name__ == "__main__":
    client = AdbClient()
    print("adb:", client.adb_path)
    print("devices:", client.devices())
    print("resolution:", client.resolution())
