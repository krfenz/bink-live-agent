"""流式屏幕采集（移植自 ClashRoyaleBuildABot 的 emulator）。

用 ``adb shell screenrecord --output-format=h264`` 连续推流，PyAV 解码，
后台线程始终保留**最新一帧**。比 ``adb screencap`` 逐帧截屏快两个数量级
（实测 screencap ~1300ms/帧，流式 ~30fps）。

用法::

    cap = ScreenrecordCapture(adb_path, serial, width=1080, height=1920)
    cap.start()
    frame = cap.latest()      # PIL Image（368x652），随时取最新帧
    cap.stop()
"""

from __future__ import annotations

import base64
import subprocess
import threading
import time
from pathlib import Path

from loguru import logger


class ScreenrecordCapture:
    def __init__(self, adb_path: str, serial: str = "", width: int = 1080, height: int = 1920,
                 out_size: tuple[int, int] = (368, 652), bit_rate: str = "8M",
                 gpu_decode: bool = True, convert_fps: float = 12.0):
        self.adb_path = adb_path
        self.serial = serial
        self.width = width
        self.height = height
        self.out_size = out_size
        self.bit_rate = bit_rate
        self.gpu_decode = gpu_decode
        # 转成 PIL 的频率上限：解码在 GPU，但缩放/转色在 CPU，
        # 游戏只需要几帧/秒，没必要每帧都转（省大量 CPU）。
        self.convert_fps = max(1.0, float(convert_fps))

        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._stop.set()
        self.count = 0

    def _shell_cmd(self) -> str:
        # screenrecord 单次最长 179s，用 while 循环续上。
        script = (
            "while true; do "
            f"screenrecord --output-format=h264 --time-limit 179 "
            f"--size {self.width}x{self.height} --bit-rate {self.bit_rate} -; "
            "done\n"
        )
        b64 = base64.standard_b64encode(script.encode("utf-8")).decode("utf-8")
        return f"echo {b64} | base64 -d | sh"

    def start(self) -> None:
        if not self._stop.is_set():
            return
        self._stop.clear()
        cmd = [self.adb_path]
        if self.serial:
            cmd += ["-s", self.serial]
        cmd += ["shell", self._shell_cmd()]
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, bufsize=0,
        )
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ScreenrecordCapture")
        self._thread.start()
        logger.info(f"[采集] screenrecord 已启动 {self.width}x{self.height} -> {self.out_size}")

    def _create_codec(self):
        """优先用 NVDEC（h264_cuvid，GPU 解码）省 CPU，失败回退软件解码。

        并设置 ``skip_frame=NONREF``：只解码参考帧，跳过非参考帧，
        大幅减少解码量；非参考帧不被后续帧依赖，跳过不影响画面正确性。
        """
        import av

        codec = None
        if self.gpu_decode:
            try:
                codec = av.codec.CodecContext.create("h264_cuvid", "r")
            except Exception as e:  # noqa: BLE001
                logger.info(f"[采集] NVDEC 不可用，改用软件解码：{e}")
        if codec is None:
            codec = av.codec.CodecContext.create("h264", "r")
        try:
            codec.skip_frame = "NONREF"
        except Exception:  # noqa: BLE001
            pass
        return codec

    def _loop(self) -> None:
        # 参考 ClashRoyaleBuildABot：用 CodecContext.parse/decode 逐段解码，
        # 再 reformat 成 rgb24（直接 av.open 会解出绿屏）。
        import av

        codec = self._create_codec()
        out_w, out_h = self.out_size
        min_interval = 1.0 / self.convert_fps
        last_convert = 0.0
        stdout = self._proc.stdout if self._proc is not None else None
        try:
            for line in iter(stdout.readline, b""):
                if self._stop.is_set():
                    break
                if not line:
                    continue
                line = line.replace(b"\r\n", b"\n")
                packets = codec.parse(line)
                if not packets:
                    continue
                frames = codec.decode(packets[-1])
                if not frames:
                    continue
                now = time.time()
                if now - last_convert < min_interval:
                    # 这帧不转（GPU 已解码），直接丢弃，省下 CPU 的缩放/转色。
                    del frames
                    continue
                last_convert = now
                # 取最新一帧，reformat 成 rgb24 再转 PIL；帧对象没有 close()，
                # 靠丢弃引用让 GC 回收底层缓冲。
                img = frames[-1].reformat(width=out_w, height=out_h, format="rgb24").to_image()
                del frames
                with self._lock:
                    self._frame = img
                    self.count += 1
        except Exception as e:  # noqa: BLE001
            if not self._stop.is_set():
                logger.warning(f"[采集] 流解码结束：{e}")
        finally:
            try:
                codec.close()
            except Exception:
                pass

    def latest(self):
        with self._lock:
            return self._frame

    def stop(self) -> None:
        self._stop.set()
        proc, self._proc = self._proc, None
        if proc is not None:
            # 杀掉 adb shell（含手机端 while 循环），并 wait 回收句柄，防止进程泄漏。
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
