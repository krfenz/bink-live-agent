"""
启动本地从模型推理服务（llama.cpp，OpenAI 兼容 /v1）。

用法：
    python local_model.py                          # 用默认模型和端口
    python local_model.py --model path.gguf
    python local_model.py --port 8000 --n-ctx 2048

启动后，config.yaml 里 fallback.local 指向：
    base_url: "http://127.0.0.1:8000/v1"
    model_name: "qwen2.5-3b-instruct"

默认模型路径可用环境变量 LOCAL_MODEL_PATH 覆盖。
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_MODEL_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"


def default_model_path() -> str:
    """默认 GGUF 路径：环境变量 > 项目内 models/ > 用户目录 > 空（需显式指定）。"""
    env = os.environ.get("LOCAL_MODEL_PATH", "").strip()
    if env:
        return env
    for cand in (
        _HERE / "models" / _MODEL_FILE,
        Path.home() / ".ollama-models" / _MODEL_FILE,
    ):
        if cand.is_file():
            return str(cand)
    return ""


DEFAULT_MODEL = default_model_path()


def main():
    parser = argparse.ArgumentParser(description="启动本地从模型 API 服务（llama.cpp）")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="GGUF 模型路径")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--n-ctx", type=int, default=2048, help="上下文长度")
    parser.add_argument("--n-gpu-layers", type=int, default=0,
                        help="0=纯 CPU；-1=全部放 GPU（需要 CUDA 版 llama-cpp-python）")
    parser.add_argument("--chat-format", default="chatml", help="对话模板，Qwen2.5 用 chatml")
    args = parser.parse_args()

    model = Path(args.model)
    if not model.exists():
        print(f"模型文件不存在：{model}")
        print("可用环境变量 LOCAL_MODEL_PATH 指定，或用 --model 传入。")
        sys.exit(1)

    cmd = [
        sys.executable, "-m", "llama_cpp.server",
        "--model", str(model),
        "--host", args.host,
        "--port", str(args.port),
        "--n_ctx", str(args.n_ctx),
        "--n_gpu_layers", str(args.n_gpu_layers),
        "--chat_format", args.chat_format,
    ]
    print(f"启动本地从模型服务：{model.name} @ http://{args.host}:{args.port}/v1")
    print("（按 Ctrl+C 停止）")
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n已停止。")
    except FileNotFoundError:
        print("未安装 llama-cpp-python，请先安装。")
    except subprocess.CalledProcessError as e:
        print(f"启动失败（exit {e.returncode}）：请检查 llama-cpp-python 是否安装正确。")


if __name__ == "__main__":
    main()
