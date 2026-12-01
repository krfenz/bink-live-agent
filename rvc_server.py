"""
RVC 常驻转换服务（必须用 RVC 自带的 runtime python 运行）。

启动后从 stdin 逐行读取 JSON 任务，转换完成向 stdout 输出协议行：
    READY                 启动完成
    OK                    转换成功
    ERROR <消息>          转换失败

任务 JSON 字段：
    input, output, model, index, f0_up, f0_method, index_rate, resample_sr, rms_mix_rate, protect
"""

import json
import os
import sys

# RVC 安装目录，由用户通过环境变量 RVC_ROOT 指定（见 rvc.py 注释）。
RVC_ROOT = os.environ.get("RVC_ROOT", "").strip()


def main():
    if not RVC_ROOT:
        print("RVC_ROOT 未设置：请指向你的 RVC 安装目录（含 runtime/python.exe）。"
              "详见 rvc.py 顶部注释。", file=sys.stderr)
        return 2
    os.chdir(RVC_ROOT)
    sys.path.insert(0, RVC_ROOT)
    os.environ["PATH"] = RVC_ROOT + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("weight_root", "assets/weights")
    os.environ.setdefault("index_root", "logs")
    os.environ.setdefault("outside_index_root", "assets/indices")
    os.environ.setdefault("rmvpe_root", "assets/rmvpe")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.argv = [sys.argv[0]]

    import soundfile as sf

    from configs.config import Config
    from infer.vc.modules import VC
    from infer.vc.utils import get_index_path_from_model

    config = Config()
    vc = VC(config)

    print("READY", flush=True)

    loaded_model = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break

        try:
            job = json.loads(line)
            model = job["model"]
            if model != loaded_model:
                vc.get_vc(model)
                loaded_model = model

            index_path = job.get("index") or get_index_path_from_model(model)
            _, result = vc.vc_single(
                0,
                job["input"],
                job.get("f0_up", 0),
                job.get("f0_method", "rmvpe"),
                index_path,
                job.get("index_rate", 0.75),
                job.get("resample_sr", 0),
                job.get("rms_mix_rate", 0.25),
                job.get("protect", 0.33),
            )
            if result is None or result[1] is None:
                print("ERROR conversion returned empty", flush=True)
                continue
            tgt_sr, audio = result
            sf.write(job["output"], audio, tgt_sr)
            print("OK", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
