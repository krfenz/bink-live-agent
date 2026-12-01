"""
bink 自检：检查各项功能是否就绪。

用法：
    python check.py              # 只检查配置和依赖（不花钱、不联网）
    python check.py --live       # 额外真实调用一次 LLM 和 edge-tts
"""

import argparse
import os
from pathlib import Path

OK = "[OK]"
WARN = "[!!]"
OFF = "[--]"

ROOT = Path(__file__).resolve().parent


def line(status, name, detail=""):
    print(f"{status} {name:<22} {detail}")


def check_pipeline():
    print("== 管线 / AI 能力 ==")
    try:
        from bot_config import load_bot_config
        c = load_bot_config("config.yaml")
    except Exception as e:
        line(WARN, "读取配置", f"{type(e).__name__}: {e}")
        return None

    p = c.pipeline
    line(OK if p.llm.enable else OFF, "LLM", f"{p.llm.model_id} openai_format={p.llm.openai_format}")
    key = p.llm.api_key or ""
    if key and "REPLACE" not in key:
        line(OK, "LLM Key", "已填写")
    else:
        line(WARN, "LLM Key", "未填写或仍是占位符")
    local = p.llm.fallback.local
    if local.enable:
        line(OK, "从模型 API", f"{local.model_name} @ {local.base_url} (timeout={local.timeout}s)")
    else:
        line(OFF, "从模型 API", "未启用（云端失败时无本地兜底）")
    line(OK if p.asr.enable else OFF, "ASR", p.asr.model_id)
    line(OK if p.tts.enable else OFF, "TTS(管线)", p.tts.model_id)
    line(OK if p.ocr.enable else OFF, "OCR", p.ocr.model_id)
    line(OK if p.img_cap.enable else OFF, "图像字幕", p.img_cap.model_id)
    line(OK if p.vid_cap.enable else OFF, "视频字幕", p.vid_cap.model_id)
    line(OK if p.vla.enable else OFF, "VLA(ShowUI)", "")
    return c


def check_voice(c):
    print("== 语音 ==")
    try:
        import edge_tts  # noqa: F401
        line(OK, "edge-tts", "已安装")
    except Exception:
        line(WARN, "edge-tts", "未安装")
    if c and c.voice.enable:
        line(OK, "朗读", f"音色 {c.voice.voice}")
    else:
        line(OFF, "朗读", "未启用")
    return c


def check_rvc(c):
    print("== RVC 变声 ==")
    try:
        import rvc
        if not rvc.is_available():
            line(WARN, "RVC 运行时", f"未找到 {rvc.RVC_PYTHON}")
            return
        line(OK, "RVC 运行时", str(rvc.RVC_PYTHON))
    except Exception as e:
        line(WARN, "RVC 模块", str(e))
        return

    weights = Path(rvc.RVC_ROOT) / "assets" / "weights"
    models = sorted(p.name for p in weights.glob("*.pth")) if weights.exists() else []
    line(OK if models else WARN, "音色模型", ", ".join(models) or "无")
    if c and c.voice.rvc.enable:
        target = c.voice.rvc.model
        line(OK if target in models else WARN, "当前音色", target)
    else:
        line(OFF, "RVC 变声", "未启用")


def check_live2d():
    print("== Live2D 形象 ==")
    models_dir = ROOT / "resources" / "models"
    found = sorted(models_dir.glob("*/*.model3.json"))
    if found:
        for m in found:
            line(OK, m.parent.name, m.name)
    else:
        line(WARN, "模型", "resources/models 下没有 .model3.json")

    try:
        import live2d.v3  # noqa: F401
        line(OK, "live2d-py", "已安装")
    except Exception:
        line(WARN, "live2d-py", "未安装")


def check_bot(c):
    print("== 机器人 ==")
    if c is None:
        return
    b = c.live_stream.bilibili
    if b.enable and b.room_id > 0:
        line(OK, "B站弹幕", f"room_id={b.room_id}")
    elif b.enable:
        line(WARN, "B站弹幕", "已启用但 room_id 未填")
    else:
        line(OFF, "B站弹幕", "未启用")
    if c.proactive.enable:
        line(OK, "主动交流", f"每 {c.proactive.interval}s")
    else:
        line(OFF, "主动交流", "未启用")
    line(OK, "角色人设", c.character.bot_name)


def check_live(c):
    if c is None:
        return
    print("== 真实调用测试 ==")
    from hub import PipelineHub
    hub = PipelineHub(c)
    try:
        pred = hub.chat("请只回复两个字：在的")
        line(OK if pred else WARN, "LLM 调用", (pred.response[:30] if pred else "无响应"))
    except Exception as e:
        line(WARN, "LLM 调用", f"{type(e).__name__}: {str(e)[:50]}")

    try:
        from voice import synthesize
        p = synthesize("测试")
        line(OK, "edge-tts 合成", f"{p.stat().st_size} bytes")
    except Exception as e:
        line(WARN, "edge-tts 合成", f"{type(e).__name__}: {e}")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--live", action="store_true", help="真实调用 LLM / edge-tts")
    a = args.parse_args()

    c = check_pipeline()
    check_voice(c)
    check_rvc(c)
    check_live2d()
    check_bot(c)
    if a.live:
        check_live(c)
    print("\n提示：带 [--] 表示未启用，[!!] 表示有问题，[OK] 表示就绪。")


if __name__ == "__main__":
    main()
