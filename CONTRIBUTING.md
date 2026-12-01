# Contributing

Thanks for wanting to help! This project started as one person's livestream
setup, so the fastest way to make an impact is to **add a second game** — that
proves the "swap the game, keep the host" claim.

## 开发环境

```bash
git clone https://github.com/krfenz/bink-live-agent.git
cd bink-live-agent
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp config.example.yaml config.yaml     # 填你自己的 LLM key
python scripts/selfcheck.py            # 提交前先跑这个
```

CI 会跑 `scripts/selfcheck.py`（语法 / 配置解析 / 密钥与本机路径扫描）。**它必须通过。**

## 提交前检查清单

- [ ] `python scripts/selfcheck.py` 通过
- [ ] 没有把 `config.yaml`、`.env`、`*.onnx`、`*.pt`、`*.pth`、`memory/`、`logs/` 加进 git
- [ ] 没有写入本机绝对路径（`C:\`、`G:\`、`/home/xxx`）；用环境变量或相对路径
- [ ] 新增第三方代码时，在 `THIRD_PARTY_NOTICES.md` 里补一段（来源 + 许可证 + 改了什么）

## 想加一个新游戏？

最小改动三处（详见 README「换成别的游戏要改什么」）：

1. `game/games/<your_game>/state.py` — 把画面/插件数据变成统一 `GameState` JSON
2. `game/games/<your_game>/tactics.py` — 决策树数据 + 可选 FSM 阶段
3. `game/games/<your_game>/actions.py` — 动作白名单（只暴露游戏内语义动作）

主播链路（对话/语音/Live2D/弹幕/记忆/总控台）不用碰。

## 代码风格

- Python 3.10+，类型注解尽量加；文件头统一 `# -*- coding: utf-8 -*-`
- 中文注释和 UI 文案是这个项目的一部分，保持一致性
- 重依赖（torch / live2d / PyQt5）不要进 `requirements.txt` 的必装项，放 optional
- 新功能破坏现有配置时，在 `config.example.yaml` 里加注释说明

## 提 PR

- 一个 PR 一件事，标题用中文或英文都行
- 描述里写清楚：**改了什么 / 为什么 / 怎么验证的**
- 涉及游戏自动化的改动，请确认仍遵守 Supercell 服务条款（仅个人学习研究，不进正式对局）

## 报告问题

请附上：操作系统、Python 版本、`python check.py` 的输出、以及相关日志片段（**记得去掉 API key**）。