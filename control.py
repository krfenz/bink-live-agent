"""
bink 可视化总控 —— 运行这一个文件即可控制全部功能。

    python control.py

包含：
    - 聊天面板 + 内嵌 Live2D 形象（回复时口型同步）
    - 一键启停机器人（B 站弹幕 / 主动交流 / 语音 / RVC）
    - 本地兜底模型服务（local_model.py）启停
    - 健康检查（复用 check.py）+ 实时日志
    - config.yaml 可视化编辑（表单 + 原文）
"""

from __future__ import annotations

import os
import sys
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # 让 config.yaml / bink.log / resources 等相对路径都正确


def _preload_system_vc_runtime() -> None:
    """在导入 PyQt5 之前，先把系统新版 VC++ 运行时载入进程。

    PyQt5 5.15.x 自带一份很旧的 MSVCP140.dll / VCRUNTIME140.dll（14.26），
    而 onnxruntime / live2d 等扩展是用新版 MSVC 编译的。两者混用时会在
    线程/异常处理里触发 0xC0000005（访问冲突）导致启动闪退。
    先加载 system32 里的新版运行时，Qt 就会复用它，冲突消失。
    必须在 `from PyQt5...` 之前调用。
    """
    import ctypes

    handles = []
    for name in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
                 "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll"):
        try:
            handles.append(ctypes.CDLL(name))
        except OSError:
            pass
    # 保留引用，避免被回收。
    globals()["_VC_RUNTIME_HANDLES"] = handles


_preload_system_vc_runtime()

# 限制数值库线程数（必须在 numpy/onnxruntime/ctranslate2 导入前），避免单进程吃满 CPU。
from common.sysinfo import limit_math_threads  # noqa: E402

limit_math_threads()

import yaml
from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStatusBar,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from bot_config import BotConfig, load_bot_config
from bot_engine import BotEngine
from common.resource_guard import guard
from common.sysinfo import (
    available_ram_gb,
    free_vram_gb_cached,
    has_enough_ram,
    ram_usage,
    setup_temp_dir,
)

# 尽早把临时目录指到项目内，避免 C 盘被 edge-tts / pydub / RVC 塞满。
setup_temp_dir(ROOT)

CONFIG_PATH = ROOT / "config.yaml"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOG_LEVEL = os.environ.get("BINK_LOG_LEVEL", "INFO").upper()

# 本地 CPU 版 3B 模型常驻约 3.5GB 内存，低于此值就提醒。
LOCAL_MODEL_MIN_RAM_GB = 4.0

LLM_MODELS = [
    "deepseek-chat",
    "moonshot-v1-8k",
    "doubao-seed-1-6-flash-250715",
]

MAX_LOG_BLOCKS = 2000
MAX_CHAT_BLOCKS = 1000

#: 深色主题（现代化：圆角卡片 / 统一配色 / 清晰层级）。整体尺寸按「小」调过。
STYLE = """
* { font-family: "Microsoft YaHei UI", "Segoe UI", "PingFang SC", sans-serif; }
QWidget { background: #15161a; color: #e8eaf0; font-size: 11px; }
QMainWindow, QDialog { background: #15161a; }

#header { background: #1b1d23; border: 1px solid #2b2f3d; border-radius: 9px; }
#title { font-size: 15px; font-weight: 700; color: #eef1f8; padding-left: 4px; }
#subtitle { color: #7d8496; font-size: 10px; padding-left: 6px; }
#chip { background: #232633; border: 1px solid #333849; border-radius: 9px;
        padding: 2px 8px; color: #b9c0d4; font-size: 10px; }
#chipOn { background: #14352a; border: 1px solid #2f7d5b; border-radius: 9px;
          padding: 2px 8px; color: #5fe0a8; font-size: 10px; }
#chipWarn { background: #3a2c17; border: 1px solid #7d5f2f; border-radius: 9px;
            padding: 2px 8px; color: #ffc46b; font-size: 10px; }

QPushButton { background: #232633; border: 1px solid #333849; border-radius: 6px;
              padding: 4px 10px; color: #dfe3ee; }
QPushButton:hover { background: #2b3040; border-color: #4a5170; }
QPushButton:pressed { background: #1d202a; }
QPushButton:disabled { color: #5a6070; background: #1d1f26; border-color: #2a2e3a; }
QPushButton#primary { background: #4c6ef5; border: 1px solid #4c6ef5; color: #ffffff; font-weight: 600; }
QPushButton#primary:hover { background: #5c7cff; }
QPushButton#danger { background: #3a1f24; border: 1px solid #7d3a45; color: #ff9aa8; }

QTabWidget::pane { border: 1px solid #2b2f3d; border-radius: 9px; background: #1a1c22; top: -1px; }
QTabBar::tab { background: transparent; color: #8b93a8; padding: 5px 12px; margin: 4px 3px 0 0;
               border-radius: 6px; font-weight: 600; }
QTabBar::tab:selected { background: #262a37; color: #ffffff; }
QTabBar::tab:hover:!selected { color: #c8cee0; }

QGroupBox { background: #1b1d23; border: 1px solid #2b2f3d; border-radius: 9px;
            margin-top: 11px; padding: 9px 9px 6px 9px; font-weight: 600; color: #cfd5e6; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #8b93a8; }

QLineEdit, QComboBox, QSpinBox, QPlainTextEdit, QTextBrowser, QTextEdit {
    background: #101116; border: 1px solid #2f3446; border-radius: 6px;
    padding: 4px 7px; color: #e8eaf0; selection-background-color: #4c6ef5; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QPlainTextEdit:focus { border-color: #4c6ef5; }
QComboBox::drop-down { border: none; width: 16px; }
QComboBox QAbstractItemView { background: #1b1d23; border: 1px solid #2f3446;
    selection-background-color: #2b3040; color: #e8eaf0; outline: none; }

QCheckBox { spacing: 6px; color: #cfd5e6; }
QCheckBox::indicator { width: 14px; height: 14px; border-radius: 4px;
    border: 1px solid #454c66; background: #101116; }
QCheckBox::indicator:checked { background: #4c6ef5; border-color: #4c6ef5; }

QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #333849; border-radius: 4px; min-height: 22px; }
QScrollBar::handle:vertical:hover { background: #4a5170; }
QScrollBar:horizontal { background: transparent; height: 8px; margin: 2px; }
QScrollBar::handle:horizontal { background: #333849; border-radius: 4px; min-width: 22px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

QToolTip { background: #232633; color: #e8eaf0; border: 1px solid #333849; padding: 4px; }
QStatusBar { color: #8b93a8; }
QMessageBox { background: #1b1d23; }
"""


def _nested_get(data: dict, keys: list[str], default=None):
    cur = data
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _nested_set(data: dict, keys: list[str], value):
    cur = data
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


class Bridge(QObject):
    reply = pyqtSignal(str, str, str)     # response, source, username
    event = pyqtSignal(str, str)          # kind, message
    log = pyqtSignal(str)
    speak = pyqtSignal(str)               # audio path
    check_done = pyqtSignal(str)
    engine_state = pyqtSignal(str, bool, str)   # action, ok, message
    delta = pyqtSignal(str)               # streaming partial text (cumulative)


class ControlCenter(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("bink · 直播 AI 总控")
        self.resize(660, 470)

        self.engine: BotEngine | None = None
        self.local_proc: subprocess.Popen | None = None
        self.canvas = None
        self._live2d = None
        self._engine_busy = False
        self._streaming = False
        self._pending_chat: list[str] = []

        self.bridge = Bridge()
        self.bridge.reply.connect(self._on_reply)
        self.bridge.event.connect(self._on_event)
        self.bridge.log.connect(self._append_log)
        self.bridge.speak.connect(self._on_speak)
        self.bridge.check_done.connect(self._on_check_done)
        self.bridge.engine_state.connect(self._on_engine_state)
        self.bridge.delta.connect(self._on_delta)

        # 防死机：资源告急时自动降级（暂停重负载学习）并告警。
        guard.on_critical(self._on_resource_critical)

        self._setup_logging()
        self._build_ui()
        self._init_live2d()
        self._populate_forms_from_file()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(1000)

        self._set_engine_ui(False)

        # 启动提速：把「麦克风枚举」（PyAudio ~0.2s）与「自学习计数」（需重导入
        # clash_royale 整包 ~0.35s）从建窗阶段挪到窗口显示之后，窗口更快可见、首帧不卡。
        QTimer.singleShot(80, self._reload_mic_devices)
        QTimer.singleShot(160, self._refresh_learn_status)

    # ================================================================= UI 构建
    def _setup_logging(self):
        """把 loguru 输出接到 Qt（含管线的 DEBUG/警告），替代轮询日志文件。"""
        try:
            from loguru import logger

            logger.remove()
            logger.add(
                sys.stderr,
                level=LOG_LEVEL,
                format="{time:HH:mm:ss} | {level: <7} | {name}:{function}:{line} - {message}",
            )
            logger.add(
                self._qt_log_sink,
                level=LOG_LEVEL,
                format="{time:HH:mm:ss} | {level: <7} | {message}",
            )
        except Exception:
            pass

    def _qt_log_sink(self, message):
        self.bridge.log.emit(str(message).rstrip("\n"))

    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)
        root.addWidget(self._build_header())

        # ---------------- 标签页（每页套滚动容器，窗口才能真的缩小） ----------------
        self.tabs = QTabWidget()
        for builder, name in ((self._build_chat_tab, "指挥台"),
                              (self._build_game_tab, "游戏"),
                              (self._build_service_tab, "服务"),
                              (self._build_config_tab, "设置"),
                              (self._build_log_tab, "日志")):
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setFrameShape(QScrollArea.NoFrame)
            sa.setStyleSheet("QScrollArea{background:transparent;border:none;}")
            sa.setWidget(builder())
            self.tabs.addTab(sa, name)
        root.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self.setStyleSheet(STYLE)
        self.setMinimumSize(520, 400)

        # ---------------- 状态栏（只留提示文字，状态都搬到顶部胶囊） ----------------
        self.status = QStatusBar()
        self.setStatusBar(self.status)

    def _build_header(self) -> QWidget:
        """顶部：标题 + 主控按钮 + 状态胶囊。"""
        h = QWidget()
        h.setObjectName("header")
        row = QHBoxLayout(h)
        row.setContentsMargins(10, 7, 10, 7)
        row.setSpacing(7)

        title = QLabel("bink")
        title.setObjectName("title")
        row.addWidget(title)
        sub = QLabel("直播 AI · 可视化总控")
        sub.setObjectName("subtitle")
        row.addWidget(sub)

        self.start_btn = QPushButton("▶ 启动")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self._toggle_engine)
        row.addWidget(self.start_btn)

        folder_btn = QPushButton("打开目录")
        folder_btn.clicked.connect(self._open_folder)
        row.addWidget(folder_btn)

        row.addStretch(1)
        self.engine_label = self._make_chip("机器人：已停止")
        self.service_label = self._make_chip("服务：--")
        self.game_label = self._make_chip("游戏：未启用")
        self.res_label = self._make_chip("资源：--")
        for w in (self.engine_label, self.service_label, self.game_label, self.res_label):
            row.addWidget(w)
        # 其余状态标签仍保留（供内部更新），只是不显示在顶部。
        self.danmaku_label = QLabel("弹幕：未启用")
        self.voice_label = QLabel("语音：未启用")
        self.local_label = QLabel("本地模型：未运行")
        self.ears_label = QLabel("耳朵：未启用")
        return h

    @staticmethod
    def _make_chip(text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("chip")
        return lab

    @staticmethod
    def _chip(label: QLabel, text: str, state: str = "") -> None:
        """更新胶囊文字 + 配色（state: '' / 'on' / 'warn'）。"""
        label.setText(text)
        label.setObjectName({"on": "chipOn", "warn": "chipWarn"}.get(state, "chip"))
        label.style().unpolish(label)
        label.style().polish(label)

    def _build_live2d_group(self) -> QGroupBox:
        """Live2D 控件（总控不显示画布，勾选后弹出独立窗口）。"""
        box = QGroupBox("Live2D 形象（独立窗口）")
        v = QVBoxLayout(box)

        self.live2d_enable = QCheckBox("启用 Live2D 形象（弹出独立窗口）")
        self.live2d_enable.setChecked(False)
        self.live2d_enable.toggled.connect(self._toggle_live2d)
        v.addWidget(self.live2d_enable)

        row = QHBoxLayout()
        row.addWidget(QLabel("模型"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(self._scan_models())
        row.addWidget(self.model_combo, 1)
        row.addWidget(QLabel("帧率"))
        self.fps_combo = QComboBox()
        self.fps_combo.addItems(["15", "30", "60", "120"])
        self.fps_combo.setCurrentText("30")
        row.addWidget(self.fps_combo)
        reload_btn = QPushButton("加载/重开窗口")
        reload_btn.clicked.connect(self._reload_model)
        row.addWidget(reload_btn)
        v.addLayout(row)
        self.fps_combo.currentTextChanged.connect(lambda _: self._reload_model())

        self.live2d_status = QLabel("Live2D 未初始化")
        self.live2d_status.setWordWrap(True)
        v.addWidget(self.live2d_status)
        return box

    def _build_chat_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        self.chat_view = QTextBrowser()
        self.chat_view.setFont(QFont("Microsoft YaHei", 10))
        v.addWidget(self.chat_view, 1)

        row = QHBoxLayout()
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("输入文字与 bink 聊天，回车发送…")
        self.input_edit.returnPressed.connect(self._send_chat)
        row.addWidget(self.input_edit, 1)
        send_btn = QPushButton("发送")
        send_btn.clicked.connect(self._send_chat)
        row.addWidget(send_btn)
        v.addLayout(row)

        # 实时指挥：说一句就马上做（优先级高于它自己的决策）
        cmd_box = QGroupBox("实时指挥（你说，它马上做）")
        cf = QFormLayout(cmd_box)
        crow = QHBoxLayout()
        self.cmd_input = QLineEdit()
        self.cmd_input.setPlaceholderText("例：去卡组 / 领奖励 / 下野猪左路 / 停手，回车下发…")
        self.cmd_input.returnPressed.connect(self._send_command)
        crow.addWidget(self.cmd_input, 1)
        cmd_btn = QPushButton("执行")
        cmd_btn.clicked.connect(self._send_command)
        crow.addWidget(cmd_btn)
        cf.addRow(crow)
        qrow = QHBoxLayout()
        for label in ("打一局", "去卡组", "领奖励", "你会什么", "停手"):
            b = QPushButton(label)
            b.clicked.connect(lambda _, t=label: self._quick_command(t))
            qrow.addWidget(b)
        cf.addRow(qrow)
        v.addWidget(cmd_box)

        voice_box = QGroupBox("语音 / 变声")
        vf = QFormLayout(voice_box)
        self.voice_enable = QCheckBox("朗读回复")
        vf.addRow(self.voice_enable)
        self.voice_combo = QComboBox()
        self.voice_combo.addItems(self._voice_list())
        vf.addRow("edge-tts 音色", self.voice_combo)
        self.rvc_enable = QCheckBox("用 RVC 变声")
        vf.addRow(self.rvc_enable)
        self.rvc_model = QComboBox()
        self.rvc_model.addItems(self._rvc_models())
        vf.addRow("RVC 音色", self.rvc_model)
        apply_btn = QPushButton("应用语音设置（写入配置并重启内核）")
        apply_btn.clicked.connect(self._apply_voice_settings)
        vf.addRow(apply_btn)
        v.addWidget(voice_box)

        pm_box = QGroupBox("人格 / 记忆")
        pf = QFormLayout(pm_box)
        self.persona_combo = QComboBox()
        self.persona_combo.addItems(self._persona_list())
        pf.addRow("人格包", self.persona_combo)
        persona_btn = QPushButton("应用人格（写入配置并重启）")
        persona_btn.clicked.connect(self._apply_persona)
        pf.addRow(persona_btn)
        self.cfg_memory_enable = QCheckBox("启用记忆")
        pf.addRow(self.cfg_memory_enable)
        mem_row = QHBoxLayout()
        clear_mem = QPushButton("清空记忆")
        clear_mem.clicked.connect(self._clear_memory)
        mem_row.addWidget(clear_mem)
        self.memory_label = QLabel("记忆：0 条")
        mem_row.addWidget(self.memory_label)
        pf.addRow(mem_row)
        v.addWidget(pm_box)
        return w

    def _build_game_tab(self) -> QWidget:
        """游戏相关：语音教学 / 实时指挥 / 麦克风（和聊天分开，主界面更清爽）。"""
        w = QWidget()
        v = QVBoxLayout(w)

        # 皇室战争 · 语音教学：**连麦说话即可教**（无文字输入框），它记进长期记忆并照着用。
        teach_box = QGroupBox("皇室战争 · 语音教学（连麦说话即可教）")
        tf = QFormLayout(teach_box)
        self.teach_label = QLabel("经验：暂无")
        self.teach_label.setWordWrap(True)
        tf.addRow(self.teach_label)
        self.coach_enable = QCheckBox("允许 bink 主动提问（对局里问你没教过的牌）")
        self.coach_enable.setChecked(True)
        self.coach_enable.toggled.connect(self._toggle_coach)
        tf.addRow(self.coach_enable)
        ask_btn = QPushButton("让它提问")
        ask_btn.clicked.connect(self._ask_game)
        tf.addRow(ask_btn)
        v.addWidget(teach_box)

        # 实时指挥已移到「指挥台」页（和聊天放一起，语义更顺）。
        # 麦克风 / 语音识别：选设备、看电平、测识别（不用盲测）
        mic_box = QGroupBox("麦克风 / 语音识别（说话教学用）")
        mf = QFormLayout(mic_box)
        self.mic_combo = QComboBox()
        self.mic_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.mic_combo.setMinimumContentsLength(8)
        # 设备枚举较慢（PyAudio 实测 ~0.2s/48 设备），延后到窗口显示后再做（见 __init__）。
        mf.addRow("录音设备", self.mic_combo)
        self.mic_level = QLabel("电平：--")
        mf.addRow(self.mic_level)
        mrow = QHBoxLayout()
        lvl_btn = QPushButton("测电平(1秒)")
        lvl_btn.clicked.connect(self._test_mic_level)
        mrow.addWidget(lvl_btn)
        asr_btn = QPushButton("测识别(4秒)")
        asr_btn.clicked.connect(self._test_mic_asr)
        mrow.addWidget(asr_btn)
        save_btn2 = QPushButton("把设备写进配置")
        save_btn2.clicked.connect(self._save_mic_device)
        mrow.addWidget(save_btn2)
        mf.addRow(mrow)
        self.mic_result = QLabel("识别结果：--")
        self.mic_result.setWordWrap(True)
        mf.addRow(self.mic_result)
        v.addWidget(mic_box)
        v.addStretch(1)
        return w

    def _build_service_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        v.addWidget(self._build_live2d_group())

        local_box = QGroupBox("本地兜底模型服务（llama.cpp，OpenAI 兼容）")
        lf = QFormLayout(local_box)
        self.local_path = QLineEdit(self._default_local_model())
        lf.addRow("GGUF 模型路径", self.local_path)
        self.local_port = QSpinBox()
        self.local_port.setRange(1, 65535)
        self.local_port.setValue(8000)
        lf.addRow("端口", self.local_port)
        self.local_status = QLabel("未运行")
        lf.addRow("状态", self.local_status)
        row = QHBoxLayout()
        start_local = QPushButton("启动服务")
        start_local.clicked.connect(self._start_local_model)
        stop_local = QPushButton("停止服务")
        stop_local.clicked.connect(self._stop_local_model)
        row.addWidget(start_local)
        row.addWidget(stop_local)
        lf.addRow(row)
        v.addWidget(local_box)

        rvc_box = QGroupBox("RVC 变声运行时")
        rf = QFormLayout(rvc_box)
        self.rvc_status = QLabel("检测中…")
        rf.addRow("状态", self.rvc_status)
        open_rvc = QPushButton("打开 RVC 目录")
        open_rvc.clicked.connect(self._open_rvc_folder)
        rf.addRow(open_rvc)
        v.addWidget(rvc_box)

        learn_box = QGroupBox("自学习（手牌识别 / 对战策略）")
        lf2 = QFormLayout(learn_box)
        self.learn_status = QLabel("样本：--")
        self.learn_status.setWordWrap(True)
        lf2.addRow("进度", self.learn_status)
        row3 = QHBoxLayout()
        b_hand = QPushButton("训练对战手牌分类器")
        b_hand.setToolTip("用对战域样本训练 memory/train/hand_battle.onnx（对局手牌识别直接用）")
        b_hand.clicked.connect(lambda: self._train_learning("hand"))
        b_pol = QPushButton("训练离线策略")
        b_pol.setToolTip("用 memory/train/episodes 训练 policy_torch.pt（离线/采集用；"
                         "实战策略 policy_ref_torch.pt 需在服务器训练）")
        b_pol.clicked.connect(lambda: self._train_learning("policy"))
        b_ref = QPushButton("刷新")
        b_ref.clicked.connect(self._refresh_learn_status)
        row3.addWidget(b_hand)
        row3.addWidget(b_pol)
        row3.addWidget(b_ref)
        lf2.addRow(row3)
        v.addWidget(learn_box)
        # 自学习计数需导入 clash_royale 整包（实测 ~0.35s），延后到窗口显示后再做。

        check_box = QGroupBox("健康检查")
        cf = QVBoxLayout(check_box)
        row2 = QHBoxLayout()
        b1 = QPushButton("快速体检")
        b1.clicked.connect(lambda: self._run_check(False))
        b2 = QPushButton("体检 + 真实调用")
        b2.clicked.connect(lambda: self._run_check(True))
        row2.addWidget(b1)
        row2.addWidget(b2)
        cf.addLayout(row2)
        self.check_output = QPlainTextEdit()
        self.check_output.setReadOnly(True)
        self.check_output.setFont(QFont("Consolas", 9))
        cf.addWidget(self.check_output, 1)
        v.addWidget(check_box, 1)

        self._refresh_rvc_status()
        return w

    # ================================================================ 自学习
    def _learn_counts(self):
        try:
            from game.games.clash_royale.policy_ref import REF_MODEL_PATH
            from game.games.clash_royale.vision.hand_cnn import BATTLE_ONNX, SAMPLES_DIR

            total = classes = 0
            d = Path(SAMPLES_DIR)
            if d.exists():
                for sub in d.iterdir():
                    if sub.is_dir() and not sub.name.startswith("_"):
                        n = len(list(sub.glob("*.png")))
                        if n:
                            classes += 1
                            total += n
            return total, classes, Path(BATTLE_ONNX).exists(), Path(REF_MODEL_PATH).exists()
        except Exception:
            return 0, 0, False, False

    def _refresh_learn_status(self):
        try:
            total, classes, hand_ok, pol_ok = self._learn_counts()
            self.learn_status.setText(
                f"手牌样本 {total} 张 / {classes} 类 ｜ 对战手牌分类器(hand_battle.onnx)："
                f"{'就绪' if hand_ok else '未训练'}"
                f" ｜ 对战策略(policy_ref_torch.pt)：{'就绪' if pol_ok else '未训练'}")
        except Exception:
            pass

    def _train_learning(self, which: str):
        import threading

        self._append_log(f"[训练] 开始训练 {which}…")

        def work():
            try:
                if which == "hand":
                    # 对战手牌专用分类器（纯对战域样本）→ memory/train/hand_battle.onnx
                    from game.games.clash_royale.vision.hand_cnn import train_battle

                    r = train_battle()
                else:
                    # 离线策略（DT/StARformer）→ memory/train/policy_torch.pt（历史/采集用）
                    import argparse

                    from game.games.clash_royale.offline import train as offline_train

                    args = argparse.Namespace(
                        samples=str(offline_train.EPISODES_DIR),
                        out=str(offline_train.DEFAULT_OUT),
                        arch="dt", n_step=50, epochs=40, batch=16, lr=6e-4,
                        weight_decay=0.1, dropout=0.1, n_embd=192, n_head=6,
                        n_block=4, n_inner=2, max_delay=20, max_timestep=4096,
                        gap=8.0, val_ratio=0.2, class_weight=True,
                        min_labeled=50, limit=0, device="auto", seed=42)
                    r = offline_train.train(args)
                self._append_log(f"[训练] {which} 结果：{r}")
            except Exception as e:  # noqa: BLE001
                self._append_log(f"[训练] {which} 失败：{e}")
            self._refresh_learn_status()

        threading.Thread(target=work, daemon=True).start()

    def _build_config_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        form_box = QGroupBox("常用设置（改完点“表单 → 文本”再“保存”）")
        f = QFormLayout(form_box)

        self.cfg_llm_model = QComboBox()
        self.cfg_llm_model.setEditable(True)
        self.cfg_llm_model.addItems(LLM_MODELS)
        f.addRow("LLM 模型", self.cfg_llm_model)

        self.cfg_llm_key = QLineEdit()
        self.cfg_llm_key.setEchoMode(QLineEdit.Password)
        f.addRow("LLM API Key", self.cfg_llm_key)

        self.cfg_llm_url = QLineEdit()
        f.addRow("LLM predict_url", self.cfg_llm_url)

        self.cfg_local_enable = QCheckBox("启用本地从模型兜底")
        f.addRow(self.cfg_local_enable)
        self.cfg_local_url = QLineEdit()
        f.addRow("本地 base_url", self.cfg_local_url)

        self.cfg_bot_name = QLineEdit()
        f.addRow("机器人名字", self.cfg_bot_name)
        self.cfg_max_history = QSpinBox()
        self.cfg_max_history.setRange(0, 200)
        f.addRow("历史条数", self.cfg_max_history)
        self.cfg_persona = QPlainTextEdit()
        self.cfg_persona.setFixedHeight(72)
        f.addRow("人设", self.cfg_persona)

        self.cfg_bili_enable = QCheckBox("启用 B 站弹幕")
        f.addRow(self.cfg_bili_enable)
        self.cfg_room_id = QLineEdit()
        f.addRow("直播间房间号", self.cfg_room_id)
        self.cfg_sessdata = QLineEdit()
        self.cfg_sessdata.setEchoMode(QLineEdit.Password)
        f.addRow("SESSDATA", self.cfg_sessdata)
        self.cfg_bili_jct = QLineEdit()
        f.addRow("bili_jct", self.cfg_bili_jct)
        self.cfg_buvid3 = QLineEdit()
        f.addRow("buvid3", self.cfg_buvid3)

        self.cfg_proactive_enable = QCheckBox("启用主动交流")
        f.addRow(self.cfg_proactive_enable)
        self.cfg_proactive_interval = QSpinBox()
        self.cfg_proactive_interval.setRange(5, 3600)
        f.addRow("主动间隔(秒)", self.cfg_proactive_interval)

        self.cfg_ears_enable = QCheckBox("启用耳朵（麦克风）")
        f.addRow(self.cfg_ears_enable)
        self.cfg_game_enable = QCheckBox("启用游戏控制器")
        f.addRow(self.cfg_game_enable)
        self.cfg_game_mode = QComboBox()
        self.cfg_game_mode.addItems(["generic", "clash_royale"])
        f.addRow("游戏模式", self.cfg_game_mode)
        self.cfg_game_dry_run = QCheckBox("游戏只观察（干跑）")
        f.addRow(self.cfg_game_dry_run)
        self.cfg_game_interval = QSpinBox()
        self.cfg_game_interval.setRange(2, 60)
        f.addRow("决策间隔(秒)", self.cfg_game_interval)

        self.cfg_cr_state = QComboBox()
        self.cfg_cr_state.setEditable(True)
        self.cfg_cr_state.addItems(["stream", "crbot", "window", "adb", "vision", "manual"])
        f.addRow("皇室战争·状态来源", self.cfg_cr_state)
        self.cfg_cr_executor = QComboBox()
        self.cfg_cr_executor.addItems(["dry", "adb", "pynput"])
        f.addRow("皇室战争·执行", self.cfg_cr_executor)
        self.cfg_cr_dry = QCheckBox("皇室战争·只观察（干跑）")
        f.addRow(self.cfg_cr_dry)

        v.addWidget(form_box)

        row = QHBoxLayout()
        reload_btn = QPushButton("从文件重载")
        reload_btn.clicked.connect(self._populate_forms_from_file)
        form_btn = QPushButton("表单 → 文本")
        form_btn.clicked.connect(self._form_to_text)
        save_btn = QPushButton("保存到 config.yaml")
        save_btn.clicked.connect(self._save_config)
        row.addWidget(reload_btn)
        row.addWidget(form_btn)
        row.addWidget(save_btn)
        v.addLayout(row)

        v.addWidget(QLabel("config.yaml 原文（保存后注释会丢失）"))
        self.yaml_edit = QPlainTextEdit()
        self.yaml_edit.setFont(QFont("Consolas", 9))
        v.addWidget(self.yaml_edit, 1)
        return w

    def _build_log_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("实时日志（bink.log + 内核输出）"))
        row.addStretch(1)
        clear_btn = QPushButton("清空")
        clear_btn.clicked.connect(lambda: self.log_view.clear())
        row.addWidget(clear_btn)
        v.addLayout(row)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", 9))
        v.addWidget(self.log_view, 1)
        return w

    # ================================================================ Live2D
    def _scan_models(self) -> list[str]:
        return sorted(str(p) for p in (ROOT / "resources" / "models").glob("*/*.model3.json"))

    def _init_live2d(self):
        # 省内存：没勾选就不加载 Live2D 原生库（live2d.init() 会常驻）。
        if not self.live2d_enable.isChecked():
            self.live2d_status.setText("已关闭（勾选可弹出独立窗口）")
            return
        try:
            import live2d.v3 as live2d

            live2d.init()
            self._live2d = live2d
        except Exception as e:  # noqa: BLE001
            self.live2d_status.setText(f"Live2D 不可用：{e}")
            return
        if self.model_combo.count():
            self._load_model(self.model_combo.currentText())
        else:
            self.live2d_status.setText("resources/models 下没有找到 .model3.json")

    def _toggle_live2d(self, enabled: bool):
        if not enabled:
            if self.canvas is not None:
                self.canvas.hide()
            self.live2d_status.setText("已关闭")
            return
        # 按需加载 Live2D 原生库（未加载时先初始化）。
        if self._live2d is None:
            self._init_live2d()
        if self.canvas is not None:
            self.canvas.show()
            self.canvas.raise_()
            self.live2d_status.setText(f"已显示：{Path(self.canvas._model_path).parent.name}")
        elif self._live2d is not None and self.model_combo.count():
            self._load_model(self.model_combo.currentText())

    def _reload_model(self):
        if not self.live2d_enable.isChecked():
            return
        if self.model_combo.currentText():
            self._load_model(self.model_combo.currentText())

    def _load_model(self, path: str):
        """打开一个独立的 Live2D 窗口（总控里不再内嵌画布）。"""
        if self._live2d is None:
            return
        try:
            from services.live2d.live2d_canvas import Live2DCanvas

            fps = int(self.fps_combo.currentText())
            new = Live2DCanvas(path=path, lip_sync_n=3, translucent=False,
                               fixed_size=False, fps=fps)
            new.setWindowTitle("bink Live2D")
            new.resize(480, 720)
            if self.canvas is not None:
                try:
                    self.canvas.close()
                except Exception:
                    pass
            self.canvas = new
            new.show()
            new.raise_()
            self.live2d_status.setText(f"已弹出独立窗口：{Path(path).parent.name}")
        except Exception as e:  # noqa: BLE001
            self.live2d_status.setText(f"加载失败：{e}")

    def _on_speak(self, path: str):
        if self.canvas is not None:
            try:
                self.canvas.wavHandler.Start(path)
            except Exception as e:  # noqa: BLE001
                self._append_log(f"[口型] 同步失败：{e}")

    # ================================================================ 机器人
    def _toggle_engine(self):
        if self._engine_busy:
            return
        if self.engine is not None and self.engine.running:
            self._run_engine_task("stop")
        else:
            self._run_engine_task("start")

    def _start_engine_async(self, pending_text: str = ""):
        self._run_engine_task("start", pending_text)

    def _restart_engine_async(self):
        self._run_engine_task("restart")

    def _run_engine_task(self, action: str, pending_text: str = ""):
        if self._engine_busy:
            return
        self._engine_busy = True
        self.start_btn.setEnabled(False)
        self.start_btn.setText("处理中…")
        threading.Thread(
            target=self._engine_task_worker,
            args=(action, pending_text),
            daemon=True,
            name="EngineTask",
        ).start()

    def _engine_task_worker(self, action: str, pending_text: str):
        """在后台线程里启停内核，避免 stop() join 线程/关 RVC 卡住界面。"""
        try:
            if action in ("stop", "restart") and self.engine is not None:
                self.engine.stop()
                self.engine = None
            if action in ("start", "restart"):
                config = load_bot_config(CONFIG_PATH)
                if not config.pipeline.llm.enable:
                    self.bridge.engine_state.emit(action, False, "config.yaml 里 LLM 管线未启用。")
                    return
                engine = BotEngine(
                    config,
                    on_reply=lambda r, s, u: self.bridge.reply.emit(r or "", s or "", u or ""),
                    on_event=lambda k, m: self.bridge.event.emit(k or "", m or ""),
                    on_speak=lambda p: self.bridge.speak.emit(p or ""),
                    on_delta=lambda t: self.bridge.delta.emit(t or ""),
                )
                engine.start()
                self.engine = engine
            self.bridge.engine_state.emit(action, True, pending_text)
        except Exception as e:  # noqa: BLE001
            self.bridge.engine_state.emit(action, False, f"{type(e).__name__}: {e}")

    def _on_engine_state(self, action: str, ok: bool, message: str):
        self._engine_busy = False
        self.start_btn.setEnabled(True)
        if action == "stop":
            self._set_engine_ui(False)
            self._append_log("[总控] 机器人已停止。")
            return
        if ok:
            self._set_engine_ui(True)
            self._append_log("[总控] 机器人已启动。")
            if message:
                self._append_chat("你", message)
                self.engine.submit(message)
            if self._pending_chat:
                for t in self._pending_chat:
                    self._append_chat("你", t)
                    self.engine.submit(t)
                self._pending_chat.clear()
        else:
            self._set_engine_ui(False)
            QMessageBox.warning(self, "无法启动", message)

    def _set_engine_ui(self, running: bool):
        self.start_btn.setText("■ 停止" if running else "▶ 启动")
        self.start_btn.setObjectName("danger" if running else "primary")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        self._chip(self.engine_label, "机器人：运行中" if running else "机器人：已停止",
                   "on" if running else "")
        if not running:
            self.danmaku_label.setText("弹幕：已停止")
            self.voice_label.setText("语音：已停止")
            self.ears_label.setText("耳朵：已停止")
            self._chip(self.game_label, "游戏：已停止", "")
            self._chip(self.service_label, "服务：已停止", "")

    def _send_chat(self):
        text = self.input_edit.text().strip()
        if not text:
            return
        self.input_edit.clear()
        if self.engine is not None and self.engine.running:
            self._append_chat("你", text)
            self.engine.submit(text)
        elif self._engine_busy:
            # 内核正在启停中：先排队，启动完成后一起发，避免丢消息。
            self._pending_chat.append(text)
            self._append_log("[总控] 内核处理中，消息已排队。")
        else:
            # 未启动则先启动，启动完成后自动把这句话发出去。
            self._start_engine_async(pending_text=text)

    def _on_delta(self, text: str):
        """流式增量：首次出现时打印「bink：」前缀，之后原地追加。"""
        if not self._streaming:
            self._streaming = True
            self.chat_view.append('<b style="color:#1a73e8">bink：</b>')
        cursor = self.chat_view.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.chat_view.setTextCursor(cursor)
        self.chat_view.insertPlainText(text)
        self.chat_view.ensureCursorVisible()

    def _on_reply(self, response: str, source: str, username: str):
        if self._streaming:
            # 流式已经显示过内容，这里只收尾。
            self._streaming = False
            self.chat_view.append("")
            self._limit_blocks(self.chat_view, MAX_CHAT_BLOCKS)
        else:
            self._append_chat("bink", response)
        if source == "danmaku" and username:
            self._append_log(f"[弹幕回复] {username} -> {response}")

    def _on_event(self, kind: str, message: str):
        if kind == "danmaku":
            self._append_log(f"[弹幕] {message}")
        elif kind == "danmaku_connect":
            self.danmaku_label.setText(f"弹幕：已连接 {message}")
            self._append_log(f"[弹幕] 已连接直播间 {message}")
        elif kind == "danmaku_disconnect":
            self.danmaku_label.setText("弹幕：已断开")
            self._append_log("[弹幕] 已断开")
        elif kind == "proactive":
            self._append_log("[主动交流] 触发")

    def _append_chat(self, who: str, text: str):
        color = "#1a73e8" if who == "bink" else "#333333"
        self.chat_view.append(f'<b style="color:{color}">{who}：</b> {text}')
        self._limit_blocks(self.chat_view, MAX_CHAT_BLOCKS)

    # ================================================================ 语音设置
    def _voice_list(self) -> list[str]:
        try:
            from voice import VOICES

            return list(VOICES.values())
        except Exception:
            return ["zh-CN-XiaoxiaoNeural"]

    def _rvc_models(self) -> list[str]:
        try:
            import rvc

            weights = Path(rvc.RVC_ROOT) / "assets" / "weights"
            if weights.exists():
                return sorted(p.name for p in weights.glob("*.pth"))
        except Exception:
            pass
        return []

    def _apply_voice_settings(self):
        try:
            data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "配置错误", str(e))
            return
        _nested_set(data, ["voice", "enable"], self.voice_enable.isChecked())
        _nested_set(data, ["voice", "voice"], self.voice_combo.currentText())
        _nested_set(data, ["voice", "rvc", "enable"], self.rvc_enable.isChecked())
        if self.rvc_model.currentText():
            _nested_set(data, ["voice", "rvc", "model"], self.rvc_model.currentText())
        CONFIG_PATH.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self._populate_forms_from_file()
        self._append_log("[总控] 语音设置已保存。")
        if self.engine is not None and self.engine.running:
            self._append_log("[总控] 重启内核以应用语音设置…")
            self._restart_engine_async()

    # ================================================================ 人格 / 记忆
    def _persona_list(self) -> list[str]:
        try:
            from persona import list_personas

            return list_personas()
        except Exception:
            return []

    def _apply_persona(self):
        name = self.persona_combo.currentText().strip()
        if not name:
            return
        try:
            data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
            data["persona"] = name
            CONFIG_PATH.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                                   encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "保存失败", str(e))
            return
        self._populate_forms_from_file()
        self._append_log(f"[总控] 已切换到人格「{name}」。")
        try:
            from persona import persona_live2d_model

            model = persona_live2d_model(name)
            if model:
                if self.model_combo.findText(model) < 0:
                    self.model_combo.addItem(model)
                self.model_combo.setCurrentText(model)
                self._reload_model()
        except Exception:
            pass
        if self.engine is not None and self.engine.running:
            self._restart_engine_async()

    def _clear_memory(self):
        try:
            cfg = load_bot_config(CONFIG_PATH)
            from memory import MemoryStore

            mem = MemoryStore(cfg.memory.path, namespace=cfg.memory.namespace)
            mem.clear()
            mem.close()
            self._append_log(f"[总控] 已清空人格「{cfg.memory.namespace}」的记忆。")
            self._refresh_memory_label()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "清空失败", str(e))

    def _refresh_memory_label(self):
        count = self.engine.memory_count() if (self.engine is not None and self.engine.running) else 0
        self.memory_label.setText(f"记忆：{count} 条")

    # ================================================================ 语音教学
    def _game(self):
        return getattr(self.engine, "game", None) if self.engine is not None else None

    def _teach_game(self, text: str = ""):
        if not text:
            box = getattr(self, "teach_input", None)   # 文字输入已移除，兼容旧调用
            text = box.text().strip() if box is not None else ""
        game = self._game()
        if not text:
            return
        if game is None or not hasattr(game, "can_teach"):
            self._append_log("[教学] 游戏控制器未启用。")
            return
        box = getattr(self, "teach_input", None)
        if box is not None:
            box.clear()
        self._append_chat("你", text)
        if game.can_teach(text):
            ack = game.teach(text)
            if ack:
                self._append_chat("bink", ack)
                try:
                    self.engine.speak_text(ack)
                except Exception:
                    pass
        else:
            self._append_log("[教学] 没听出是哪张牌/什么位置，没记。试试“野猪下左路桥头”。")
        self._refresh_lessons()

    def _ask_game(self):
        game = self._game()
        coach = getattr(game, "coach", None) if game is not None else None
        if coach is None:
            self._append_log("[教学] 游戏控制器未启用。")
            return
        coach._last_ask = 0.0
        coach.pending = ""
        # 手动点「让它提问」时不受 interval 限制；in_match=False 才能真正问出来。
        q = coach.maybe_ask(in_match=False)
        if q:
            self._append_chat("bink", q)

    def _send_command(self):
        text = self.cmd_input.text().strip()
        if not text:
            return
        self.cmd_input.clear()
        self._quick_command(text)

    def _quick_command(self, text: str):
        engine = self.engine
        if engine is None or not engine.running:
            self._append_log("[指挥] 机器人未运行。")
            return
        if self._game() is None:
            self._append_log("[指挥] 游戏控制器未启用。")
            return
        self._append_chat("你", text)
        # 走内核后台调度：自然语言指挥（LLM 结合当前界面理解）在后台线程执行，
        # 不阻塞界面；确认语通过 on_reply 回到聊天区（和打字聊天同一条链路）。
        engine.submit(text, source="command")

    def _toggle_coach(self, enabled: bool):
        game = self._game()
        coach = getattr(game, "coach", None) if game is not None else None
        if coach is not None:
            coach.enabled = enabled

    def _refresh_lessons(self):
        game = self._game()
        lessons = getattr(game, "lessons", None) if game is not None else None
        if lessons is None:
            self.teach_label.setText("经验：游戏控制器未启用")
            return
        summary = lessons.summary() or "暂无"
        pending = getattr(getattr(game, "coach", None), "pending", "")
        text = f"经验：{summary}"
        if pending:
            text += f"｜正在等你回答：{pending}"
        self.teach_label.setText(text)

    # ================================================================ 麦克风
    def _reload_mic_devices(self):
        self.mic_combo.clear()
        for name in self._mic_devices():
            self.mic_combo.addItem(name)
        # 默认选中配置里的设备
        try:
            dev = str(_nested_get(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {},
                                  ["ears", "device"], ""))
            if dev:
                for i in range(self.mic_combo.count()):
                    if dev.lower() in self.mic_combo.itemText(i).lower():
                        self.mic_combo.setCurrentIndex(i)
                        break
        except Exception:
            pass

    def _mic_devices(self) -> list[str]:
        try:
            import pyaudio

            pa = pyaudio.PyAudio()
            out = []
            for i in range(pa.get_device_count()):
                d = pa.get_device_info_by_index(i)
                if d.get("maxInputChannels", 0) > 0:
                    out.append(f"{i}:{d['name']}")
            pa.terminate()
            return out
        except Exception:
            return []

    def _mic_device_value(self) -> str:
        text = self.mic_combo.currentText()
        return text.split(":", 1)[0] if text else ""

    def _build_local_asr(self):
        cfg = load_bot_config(CONFIG_PATH)
        lw = cfg.pipeline.asr.local_whisper_config
        from pipeline.asr.local_whisper import LocalWhisperPipeline

        return LocalWhisperPipeline(
            model=lw.model, device=lw.device, compute_type=lw.compute_type,
            language=lw.language, download_root=lw.download_root,
            cpu_threads=getattr(lw, "cpu_threads", 0),
            beam_size=getattr(lw, "beam_size", 5),
        )

    def _test_mic_level(self):
        dev = self._mic_device_value()
        self.mic_level.setText("电平：测量中…")

        def work():
            try:
                import numpy as np

                from ears import PyAudioSource

                src = PyAudioSource(sample_rate=16000, device=dev)
                src.open()
                mx = 0.0
                for _ in range(int(1.0 * 16000 / 480)):
                    c = src.read()
                    if c is not None and c.size:
                        mx = max(mx, float(np.sqrt(np.mean(c ** 2))))
                src.close()
                msg = f"电平：rms={mx:.4f} " + ("✅ 有声音" if mx > 0.01 else "❌ 几乎静音，换设备")
            except Exception as e:  # noqa: BLE001
                msg = f"电平：失败 {e}"
            QTimer.singleShot(0, lambda: self.mic_level.setText(msg))

        threading.Thread(target=work, daemon=True).start()

    def _test_mic_asr(self):
        dev = self._mic_device_value()
        self.mic_result.setText("识别结果：录音中（4 秒，请说话）…")

        def work():
            import tempfile

            import numpy as np
            import soundfile as sf

            try:
                from bink.data.pipeline.asr import ASRQuery

                from ears import PyAudioSource

                src = PyAudioSource(sample_rate=16000, device=dev)
                src.open()
                buf = []
                for _ in range(int(4.0 * 16000 / 480)):
                    c = src.read()
                    if c is not None:
                        buf.append(c)
                src.close()
                audio = np.concatenate(buf)
                path = tempfile.gettempdir() + "/bink_mictest.wav"
                sf.write(path, audio, 16000)
                pred = self._build_local_asr().predict(
                    ASRQuery(audio_path=path, sample_rate=16000, channels=1))
                text = (getattr(pred, "transcript", "") or "").strip() or "(没听清，换个设备或大声点)"
            except Exception as e:  # noqa: BLE001
                text = f"失败：{e}"
            QTimer.singleShot(0, lambda: self.mic_result.setText(f"识别结果：{text}"))

        threading.Thread(target=work, daemon=True).start()

    def _save_mic_device(self):
        dev = self._mic_device_value()
        try:
            data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
            _nested_set(data, ["ears", "device"], dev)
            CONFIG_PATH.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                                   encoding="utf-8")
            self._append_log(f"[麦克风] 已把设备「{dev}」写入 config.yaml（重启机器人生效）。")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "保存失败", str(e))

    # ================================================================ 本地模型
    def _default_local_model(self) -> str:
        try:
            import local_model

            return str(local_model.DEFAULT_MODEL or local_model.default_model_path())
        except Exception:
            # 兜底：项目内 models/ 或用户目录；都没有就留空，由用户手动选文件。
            here = Path(__file__).resolve().parent
            name = "qwen2.5-3b-instruct-q4_k_m.gguf"
            for cand in (here / "models" / name, Path.home() / ".ollama-models" / name):
                if cand.is_file():
                    return str(cand)
            return ""

    def _start_local_model(self):
        if self.local_proc is not None and self.local_proc.poll() is None:
            return
        model = self.local_path.text().strip()
        if model and not Path(model).exists():
            QMessageBox.warning(self, "模型不存在", f"找不到模型文件：\n{model}")
            return
        # 资源守卫：CPU 版 3B 常驻约 3.5GB，内存不足时先提醒，避免整机卡死/OOM。
        if not has_enough_ram(LOCAL_MODEL_MIN_RAM_GB):
            avail = available_ram_gb()
            text = (f"当前可用内存约 {avail:.1f} GB，低于 {LOCAL_MODEL_MIN_RAM_GB:.0f} GB。\n"
                    f"本地 CPU 模型可能占满内存导致系统卡顿。仍要启动吗？")
            if QMessageBox.question(self, "内存不足", text) != QMessageBox.Yes:
                return
        cmd = [sys.executable, "local_model.py", "--port", str(self.local_port.value())]
        if model:
            cmd += ["--model", model]
        try:
            self.local_proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="ignore",
                creationflags=CREATE_NO_WINDOW,
            )
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "启动失败", str(e))
            return
        self.local_status.setText(f"启动中（PID {self.local_proc.pid}）")
        threading.Thread(target=self._pump_local_output, daemon=True).start()
        self._append_log("[本地模型] 正在启动…")
        # 关键：让路由（dispatcher）指向这个服务，否则「备用模型」其实没被用上。
        self._sync_local_base_url()

    def _sync_local_base_url(self):
        try:
            data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
            base = f"http://127.0.0.1:{self.local_port.value()}/v1"
            _nested_set(data, ["pipeline", "llm", "fallback", "local", "base_url"], base)
            CONFIG_PATH.write_text(
                yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
            self.cfg_local_url.setText(base)
            if not self.cfg_local_enable.isChecked():
                self._append_log(
                    f"[本地模型] 路由 base_url 已同步为 {base}，但「启用本地从模型兜底」未勾选，"
                    f"路由不会使用它（可在配置页勾选后重启内核）。")
            else:
                self._append_log(f"[本地模型] 路由 base_url 已同步为 {base}（重启内核后生效）。")
        except Exception as e:  # noqa: BLE001
            self._append_log(f"[本地模型] 同步 base_url 失败：{e}")

    def _pump_local_output(self):
        proc = self.local_proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            self.bridge.log.emit(f"[本地模型] {line.rstrip()}")

    def _stop_local_model(self):
        if self.local_proc is not None and self.local_proc.poll() is None:
            self.local_proc.terminate()
            self._append_log("[本地模型] 已发送停止信号。")
        self.local_proc = None
        self.local_status.setText("未运行")

    # ================================================================ 体检
    def _run_check(self, live: bool):
        self.check_output.setPlainText("正在检查…")
        self.tabs.setCurrentIndex(2)   # 服务 tab
        threading.Thread(target=self._check_worker, args=(live,), daemon=True).start()

    def _check_worker(self, live: bool):
        import contextlib
        import io

        import check

        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                c = check.check_pipeline()
                check.check_voice(c)
                check.check_rvc(c)
                check.check_live2d()
                check.check_bot(c)
                if live:
                    check.check_live(c)
        except Exception as e:  # noqa: BLE001
            buf.write(f"\n检查过程中出错：{type(e).__name__}: {e}\n")
        self.bridge.check_done.emit(buf.getvalue())

    def _on_check_done(self, text: str):
        self.check_output.setPlainText(text)

    def _refresh_rvc_status(self):
        try:
            import rvc

            if rvc.is_available():
                models = self._rvc_models()
                self.rvc_status.setText(f"可用（{rvc.RVC_PYTHON}）；音色 {len(models)} 个")
            else:
                self.rvc_status.setText(f"不可用：未找到 {rvc.RVC_PYTHON}")
        except Exception as e:  # noqa: BLE001
            self.rvc_status.setText(f"检测失败：{e}")

    # ================================================================ 配置
    def _populate_forms_from_file(self):
        try:
            raw = CONFIG_PATH.read_text(encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            self.yaml_edit.setPlainText(f"# 读取失败：{e}")
            return
        self.yaml_edit.setPlainText(raw)
        try:
            data = yaml.safe_load(raw) or {}
        except Exception:
            return

        self.cfg_llm_model.setCurrentText(str(_nested_get(data, ["pipeline", "llm", "model_id"], "")))
        self.cfg_llm_key.setText(str(_nested_get(data, ["pipeline", "llm", "api_key"], "")))
        self.cfg_llm_url.setText(str(_nested_get(data, ["pipeline", "llm", "predict_url"], "")))
        self.cfg_local_enable.setChecked(bool(_nested_get(data, ["pipeline", "llm", "fallback", "local", "enable"], False)))
        self.cfg_local_url.setText(str(_nested_get(data, ["pipeline", "llm", "fallback", "local", "base_url"], "")))

        self.cfg_bot_name.setText(str(_nested_get(data, ["character", "bot_name"], "")))
        self.cfg_max_history.setValue(int(_nested_get(data, ["character", "max_history"], 20) or 0))
        self.cfg_persona.setPlainText(str(_nested_get(data, ["character", "persona"], "")))

        self.cfg_bili_enable.setChecked(bool(_nested_get(data, ["live_stream", "bilibili", "enable"], False)))
        self.cfg_room_id.setText(str(_nested_get(data, ["live_stream", "bilibili", "room_id"], 0)))
        self.cfg_sessdata.setText(str(_nested_get(data, ["live_stream", "bilibili", "credential", "sessdata"], "")))
        self.cfg_bili_jct.setText(str(_nested_get(data, ["live_stream", "bilibili", "credential", "bili_jct"], "")))
        self.cfg_buvid3.setText(str(_nested_get(data, ["live_stream", "bilibili", "credential", "buvid3"], "")))

        self.cfg_proactive_enable.setChecked(bool(_nested_get(data, ["proactive", "enable"], False)))
        self.cfg_proactive_interval.setValue(int(_nested_get(data, ["proactive", "interval"], 120) or 120))

        self.voice_enable.setChecked(bool(_nested_get(data, ["voice", "enable"], False)))
        v = str(_nested_get(data, ["voice", "voice"], ""))
        if v and self.voice_combo.findText(v) < 0:
            self.voice_combo.addItem(v)
        if v:
            self.voice_combo.setCurrentText(v)
        self.rvc_enable.setChecked(bool(_nested_get(data, ["voice", "rvc", "enable"], False)))
        m = str(_nested_get(data, ["voice", "rvc", "model"], ""))
        if m and self.rvc_model.findText(m) < 0:
            self.rvc_model.addItem(m)
        if m:
            self.rvc_model.setCurrentText(m)

        persona_name = str(_nested_get(data, ["persona"], "") or "")
        if persona_name and self.persona_combo.findText(persona_name) < 0:
            self.persona_combo.addItem(persona_name)
        if persona_name:
            self.persona_combo.setCurrentText(persona_name)
        self.cfg_memory_enable.setChecked(bool(_nested_get(data, ["memory", "enable"], True)))
        self.cfg_ears_enable.setChecked(bool(_nested_get(data, ["ears", "enable"], False)))
        self.cfg_game_enable.setChecked(bool(_nested_get(data, ["game", "enable"], False)))
        self.cfg_game_mode.setCurrentText(str(_nested_get(data, ["game", "mode"], "generic")))
        self.cfg_game_dry_run.setChecked(bool(_nested_get(data, ["game", "dry_run"], True)))
        self.cfg_game_interval.setValue(int(_nested_get(data, ["game", "decision_interval"], 3) or 3))
        self.cfg_cr_state.setCurrentText(str(_nested_get(data, ["clash_royale", "state_source"], "crbot")))
        self.cfg_cr_executor.setCurrentText(str(_nested_get(data, ["clash_royale", "executor"], "dry")))
        self.cfg_cr_dry.setChecked(bool(_nested_get(data, ["clash_royale", "dry_run"], True)))

    def _form_to_text(self):
        try:
            data = yaml.safe_load(self.yaml_edit.toPlainText()) or {}
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "YAML 解析失败", str(e))
            return
        _nested_set(data, ["pipeline", "llm", "model_id"], self.cfg_llm_model.currentText())
        _nested_set(data, ["pipeline", "llm", "api_key"], self.cfg_llm_key.text())
        _nested_set(data, ["pipeline", "llm", "predict_url"], self.cfg_llm_url.text())
        _nested_set(data, ["pipeline", "llm", "fallback", "local", "enable"], self.cfg_local_enable.isChecked())
        _nested_set(data, ["pipeline", "llm", "fallback", "local", "base_url"], self.cfg_local_url.text())

        _nested_set(data, ["character", "bot_name"], self.cfg_bot_name.text())
        _nested_set(data, ["character", "max_history"], self.cfg_max_history.value())
        _nested_set(data, ["character", "persona"], self.cfg_persona.toPlainText())

        _nested_set(data, ["live_stream", "bilibili", "enable"], self.cfg_bili_enable.isChecked())
        try:
            _nested_set(data, ["live_stream", "bilibili", "room_id"], int(self.cfg_room_id.text() or 0))
        except ValueError:
            _nested_set(data, ["live_stream", "bilibili", "room_id"], 0)
        _nested_set(data, ["live_stream", "bilibili", "credential", "sessdata"], self.cfg_sessdata.text())
        _nested_set(data, ["live_stream", "bilibili", "credential", "bili_jct"], self.cfg_bili_jct.text())
        _nested_set(data, ["live_stream", "bilibili", "credential", "buvid3"], self.cfg_buvid3.text())

        _nested_set(data, ["proactive", "enable"], self.cfg_proactive_enable.isChecked())
        _nested_set(data, ["proactive", "interval"], self.cfg_proactive_interval.value())
        _nested_set(data, ["memory", "enable"], self.cfg_memory_enable.isChecked())
        _nested_set(data, ["ears", "enable"], self.cfg_ears_enable.isChecked())
        _nested_set(data, ["game", "enable"], self.cfg_game_enable.isChecked())
        _nested_set(data, ["game", "mode"], self.cfg_game_mode.currentText())
        _nested_set(data, ["game", "dry_run"], self.cfg_game_dry_run.isChecked())
        _nested_set(data, ["game", "decision_interval"], self.cfg_game_interval.value())
        _nested_set(data, ["clash_royale", "state_source"], self.cfg_cr_state.currentText())
        _nested_set(data, ["clash_royale", "executor"], self.cfg_cr_executor.currentText())
        _nested_set(data, ["clash_royale", "dry_run"], self.cfg_cr_dry.isChecked())

        self.yaml_edit.setPlainText(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
        self._append_log("[总控] 已把表单内容写入文本，记得点“保存”。")

    def _save_config(self):
        text = self.yaml_edit.toPlainText()
        try:
            data = yaml.safe_load(text) or {}
            BotConfig.model_validate(data)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "配置无效", f"保存失败：\n{e}")
            return
        CONFIG_PATH.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self._populate_forms_from_file()
        self._append_log("[总控] config.yaml 已保存。")

    # ================================================================ 杂项
    def _open_folder(self):
        os.startfile(str(ROOT))  # noqa: S606

    def _open_rvc_folder(self):
        try:
            import rvc

            os.startfile(str(rvc.RVC_ROOT))  # noqa: S606
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "打开失败", str(e))

    def _append_log(self, message: str):
        self.log_view.appendPlainText(message)
        self._limit_blocks(self.log_view, MAX_LOG_BLOCKS)

    def _limit_blocks(self, widget, max_blocks: int):
        """限制控件行数，防止长时间运行越来越卡。"""
        try:
            doc = widget.document()
            extra = doc.blockCount() - max_blocks
            if extra <= 0:
                return
            cursor = QTextCursor(doc)
            cursor.movePosition(QTextCursor.Start)
            cursor.movePosition(QTextCursor.Down, QTextCursor.KeepAnchor, extra)
            cursor.removeSelectedText()
            cursor.deleteChar()
        except Exception:
            pass

    def _tick(self):
        self._refresh_service_labels()
        self._refresh_res_label()
        self._refresh_lessons()
        self._learn_tick = getattr(self, "_learn_tick", 0) + 1
        if self._learn_tick % 5 == 0:
            self._refresh_learn_status()

    def _refresh_res_label(self):
        usage = ram_usage()
        st = guard.status()
        if usage is None:
            self._chip(self.res_label, "资源：--", "")
            return
        avail, total = usage
        vram = free_vram_gb_cached()   # 带缓存，避免每秒 spawn nvidia-smi
        text = f"内存：{avail:.1f}/{total:.1f} GB"
        if vram is not None:
            text += f" | 显存空闲：{vram:.1f} GB"
        disk = st.get("disk_free_gb")
        if disk is not None:
            text += f" | 磁盘：{disk:.1f} GB"
        cpu = st.get("cpu_percent")
        if cpu is not None:
            text += f" | CPU：{cpu:.0f}%"
        level = st.get("level")
        if level == "critical":
            self._chip(self.res_label, "⚠ 资源告急 " + text, "warn")
        elif level == "warn":
            self._chip(self.res_label, "⚠ " + text, "warn")
        else:
            self._chip(self.res_label, text, "")

    def _on_resource_critical(self, status: dict):
        """资源告急：暂停对战自学 / 界面探索，避免继续吃磁盘和 CPU。"""
        reason = status.get("reason", "")
        self.bridge.log.emit(f"[防死机] 资源告急（{reason}），已暂停对战自学/界面探索。")
        game = self._game()
        if game is None:
            return
        bl = getattr(game, "battle_learner", None)
        if bl is not None:
            bl.enabled = False
        ops = getattr(game, "ops", None)
        explorer = getattr(ops, "explorer", None) if ops is not None else None
        if explorer is not None:
            explorer.enabled = False

    def _refresh_service_labels(self):
        if self.engine is not None and self.engine.running:
            self.danmaku_label.setText(f"弹幕：{self.engine.danmaku_status}")
            self.voice_label.setText(f"语音：{self.engine.voice_status}")
            ears = getattr(self.engine, "ears", None)
            self.ears_label.setText("耳朵：" + (ears.status if ears else "未启用"))
            game = getattr(self.engine, "game", None)
            self._chip(self.game_label, "游戏：" + (game.status if game else "未启用"),
                       "on" if game else "")
        if self.local_proc is not None:
            if self.local_proc.poll() is None:
                self.local_label.setText(f"本地模型：运行中 (PID {self.local_proc.pid})")
                self.local_status.setText(f"运行中（PID {self.local_proc.pid}）")
            else:
                self.local_label.setText("本地模型：已退出")
                self.local_status.setText(f"已退出（code {self.local_proc.returncode}）")
                self.local_proc = None
        # 汇总到状态胶囊一行，避免堆 7 个标签。
        self._chip(self.service_label,
                   " | ".join([self.danmaku_label.text(), self.voice_label.text(),
                               self.ears_label.text(), self.local_label.text()]), "")
        self._refresh_memory_label()

    def closeEvent(self, event):
        try:
            if self.engine is not None:
                self.engine.stop(join_timeout=1.0)
        except Exception:
            pass
        try:
            self._stop_local_model()
        except Exception:
            pass
        try:
            if self.canvas is not None:
                self.canvas.close()
        except Exception:
            pass
        try:
            if self._live2d is not None:
                self._live2d.dispose()
        except Exception:
            pass
        event.accept()


def main():
    app = QApplication(sys.argv)
    win = ControlCenter()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
