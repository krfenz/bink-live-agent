"""
RVC 音色转换脚本（独立，必须用 RVC 自带的 runtime python 运行）。

把一个音频文件转换成目标音色，例如：
    <RVC>/runtime/python.exe rvc_convert.py in.mp3 out.wav --model deng.pth

参数：
    input            输入音频（wav/mp3 等，靠 ffmpeg 解码）
    output           输出 wav 路径
    --model          音色模型文件名（位于 RVC 的 assets/weights 下），如 deng.pth
    --index          检索索引路径（默认自动匹配）
    --f0-up         变调，男转女 +12，女转男 -12，默认 0
    --f0-method     音高提取：rmvpe(默认) / fcpe / harvest / pm
    --index-rate    索引混合比例 0~1，默认 0.75
    --resample-sr   输出重采样率，0 表示跟随模型
    --rms-mix-rate  音量包络混合 0~1，默认 0.25
    --protect       保护清辅音 0~0.5，默认 0.33
"""

import argparse
import os
import sys

# RVC 安装目录，由用户通过环境变量 RVC_ROOT 指定（见 rvc.py 注释）。
RVC_ROOT = os.environ.get("RVC_ROOT", "").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--model", default="deng.pth")
    parser.add_argument("--index", default="")
    parser.add_argument("--f0-up", type=int, default=0)
    parser.add_argument("--f0-method", default="rmvpe")
    parser.add_argument("--index-rate", type=float, default=0.75)
    parser.add_argument("--resample-sr", type=int, default=0)
    parser.add_argument("--rms-mix-rate", type=float, default=0.25)
    parser.add_argument("--protect", type=float, default=0.33)
    args = parser.parse_args()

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

    # 关键：清空 argv，避免 RVC 的 Config.arg_parse() 解析到我们的参数而报错
    sys.argv = [sys.argv[0]]

    import soundfile as sf

    from configs.config import Config
    from infer.vc.modules import VC
    from infer.vc.utils import get_index_path_from_model

    config = Config()
    vc = VC(config)
    vc.get_vc(args.model)

    index_path = args.index or get_index_path_from_model(args.model)

    info, result = vc.vc_single(
        0,
        args.input,
        args.f0_up,
        args.f0_method,
        index_path,
        args.index_rate,
        args.resample_sr,
        args.rms_mix_rate,
        args.protect,
    )
    print(info)

    if result is None or result[1] is None:
        print("转换失败")
        sys.exit(1)

    tgt_sr, audio = result
    sf.write(args.output, audio, tgt_sr)
    print("saved:", args.output)


if __name__ == "__main__":
    main()
