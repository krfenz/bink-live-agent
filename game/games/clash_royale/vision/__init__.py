"""皇室战争视觉：手牌模板匹配 + 卡名 OCR 自主认卡 + crbot ONNX 单位检测。

新的感知管线在 :mod:`..perception`（帧采集 -> 检测器 -> 时序融合 -> StateV2）。
本包保留**算法实现与自学习工具**：

* :mod:`cards_ncc` —— 手牌模板 NCC 匹配（配合 DeckLabeler 学到的模板）；
* :mod:`deck_labeler` —— 点开卡组卡 -> OCR 卡名 -> 自主打标（对标 KataCR 的 OCR 认卡）；
* :mod:`card_names_zh` —— 139 卡中文名 <-> 英文 ID；
* :mod:`crbot` —— ONNX 单位/塔/阵营检测栈；
* :mod:`screenrecord` / :mod:`buttons` —— 采集与按钮定位。

> 旧的直方图/感知哈希/颜色血条识别、旧 extractor 均已删除，统一走 OCR + NCC 模板 + ONNX。
"""

from .cards_ncc import CardMatcher
from .deck_labeler import DeckLabeler, match_card_name

__all__ = ["CardMatcher", "DeckLabeler", "match_card_name"]
