"""离线策略（PyTorch）：数据集 + DT/StARformer 模型 + 训练。

- :mod:`data` —— 从 ``memory/train/samples.jsonl`` 构建序列（对齐 :mod:`..sar` 契约）；
- :mod:`model` —— DT / StARformer（PyTorch）；
- :mod:`train` —— 训练入口（``python -m game.games.clash_royale.offline.train``）。

本包是 **bink 本地 PyTorch 训练/实验**（4 通道 ``build_feature``）。
**对战实际用的是参考原版 StARformer**：权重 ``memory/train/policy_ref_torch.pt``
由服务器训练 + :mod:`convert_flax` 转换，:func:`..policy.build_policy` 自动加载它；
``memory/train/policy_torch.pt``（本包 ``train.py`` 产出）为历史遗留，不再用于对战。
"""

from .data import SarSequenceDataset, build_episodes, load_samples, parse_x
from .model import DT, ModelConfig, StARformer, build_model

__all__ = [
    "SarSequenceDataset", "load_samples", "build_episodes", "parse_x",
    "DT", "StARformer", "ModelConfig", "build_model",
]
