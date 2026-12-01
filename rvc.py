"""
bink.rvc —— 调用 RVC 做音色转换（变声）。

原理：RVC 是「变声」不是「TTS」，所以流程是
    edge-tts 生成语音 -> RVC 换成目标音色 -> 播放

RVC 使用它自带的 Python 运行时，bink 通过子进程调用，互不干扰。
- `convert()`：一次性转换（每次重载模型，较慢，约 10s）
- `get_worker()`：常驻进程，模型只加载一次，之后每次约 1~2s（推荐）

RVC 安装目录可用环境变量 `RVC_ROOT` 覆盖。
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

# RVC 安装目录（含 runtime/python.exe 与 assets/weights）。必须由用户通过环境变量指定：
#   PowerShell:  $env:RVC_ROOT = "D:\RVC"    或在 config.yaml 同目录的 .env 里写 RVC_ROOT=...
# 未设置时 RVC 不可用，语音自动退回 Edge-TTS 原声（不影响其它链路）。
RVC_ROOT = os.environ.get("RVC_ROOT", "").strip()
RVC_PYTHON = Path(RVC_ROOT) / "runtime" / "python.exe"
_HERE = Path(__file__).resolve().parent
CONVERT_SCRIPT = _HERE / "rvc_convert.py"
SERVER_SCRIPT = _HERE / "rvc_server.py"


def is_available() -> bool:
    return (RVC_PYTHON.exists() and SERVER_SCRIPT.exists()
            and CONVERT_SCRIPT.exists())


def _check_available():
    if not is_available():
        raise FileNotFoundError(
            f"未找到 RVC 运行时或脚本：\n  {RVC_PYTHON}\n  {SERVER_SCRIPT}\n"
            f"请检查 RVC 安装路径，或设置环境变量 RVC_ROOT。"
        )


class RvcWorker:
    """常驻 RVC 进程：加载一次模型，反复转换。"""

    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self._reader: threading.Thread | None = None
        self._start()

    def _read_loop(self, proc) -> None:
        """后台线程把子进程 stdout 读进队列，这样上层可以带超时等待。"""
        try:
            if proc.stdout is not None:
                for line in iter(proc.stdout.readline, ""):
                    self._lines.put(line)
        except Exception:
            pass
        finally:
            self._lines.put(None)   # EOF：进程结束

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def _wait_line(self, timeout: float) -> str | None:
        try:
            return self._lines.get(timeout=max(0.1, timeout))
        except queue.Empty:
            return None

    def _start(self):
        _check_available()
        self._proc = subprocess.Popen(
            [str(RVC_PYTHON), str(SERVER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="ignore",
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._read_loop, args=(self._proc,),
                                        daemon=True, name="RvcReader")
        self._reader.start()
        # 等待 READY（首次启动要加载 torch / hubert，可能十几秒），带超时避免永久阻塞。
        deadline = time.time() + 120.0
        while True:
            line = self._wait_line(deadline - time.time())
            if line is None:
                self._kill()
                raise RuntimeError("RVC 常驻进程启动超时/失败（未收到 READY）")
            if line.strip() == "READY":
                break

    def convert(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        model: str = "deng.pth",
        f0_up: int = 0,
        f0_method: str = "rmvpe",
        index_rate: float = 0.75,
        resample_sr: int = 0,
        rms_mix_rate: float = 0.25,
        protect: float = 0.33,
    ) -> Path:
        input_path = Path(input_path)
        if output_path is None:
            output_path = input_path.with_name(input_path.stem + "-rvc.wav")
        output_path = Path(output_path)

        job = json.dumps({
            "input": str(input_path),
            "output": str(output_path),
            "model": model,
            "f0_up": f0_up,
            "f0_method": f0_method,
            "index_rate": index_rate,
            "resample_sr": resample_sr,
            "rms_mix_rate": rms_mix_rate,
            "protect": protect,
        }, ensure_ascii=False)

        with self._lock:
            assert self._proc is not None and self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(job + "\n")
            self._proc.stdin.flush()
            deadline = time.time() + 180.0
            while True:
                line = self._wait_line(deadline - time.time())
                if line is None:
                    raise RuntimeError("RVC 转换超时")
                s = line.strip()
                if s == "OK":
                    return output_path
                if s.startswith("ERROR"):
                    raise RuntimeError(s)

    @property
    def closed(self) -> bool:
        return self._proc is None

    def close(self):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
        except Exception:
            pass
        self._kill()


_worker: RvcWorker | None = None
_worker_lock = threading.Lock()


def get_worker() -> RvcWorker:
    """获取全局常驻 RVC 进程（首次调用时启动；已关闭则重建）。"""
    global _worker
    with _worker_lock:
        if _worker is None or _worker.closed:
            _worker = RvcWorker()
        return _worker


def convert(input_path, output_path=None, model="deng.pth", **kwargs) -> Path:
    """一次性转换（简单但慢，每次重载模型）。"""
    _check_available()
    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path.with_name(input_path.stem + "-rvc.wav")
    output_path = Path(output_path)

    cmd = [str(RVC_PYTHON), str(CONVERT_SCRIPT), str(input_path), str(output_path), "--model", model]
    for key, flag in [("f0_up", "--f0-up"), ("f0_method", "--f0-method"),
                      ("index_rate", "--index-rate"), ("resample_sr", "--resample-sr"),
                      ("rms_mix_rate", "--rms-mix-rate"), ("protect", "--protect")]:
        if key in kwargs:
            cmd += [flag, str(kwargs[key])]

    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if result.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"RVC 转换失败（code={result.returncode}）\n{result.stdout}\n{result.stderr}")
    return output_path
