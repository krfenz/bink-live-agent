# bink 游戏插件协议（BinkBridge Protocol v1）

游戏侧插件（BepInEx / MelonLoader）与 bink 之间的通信约定。
**只传结构化 JSON，不传图片、不传原始键鼠坐标。**

## 0. 传输方式

两种，二选一（`game.state_source` / `game.executor` / `plugin_mode` 配置）：

| 方式 | 状态（插件→bink） | 指令（bink→插件） | ack（插件→bink） |
| --- | --- | --- | --- |
| **file** | 插件原子写 `bink_state.json` | bink 写 `bink_cmd.json` | 随下一次状态里的 `ack` 字段 |
| **socket** | 插件连 bink 监听端口，按行发 JSON | bink 连插件监听端口，按行发 JSON | 随状态行里的 `ack` 字段 |

- 行协议：一行一个 JSON，`\n` 结尾，UTF-8。
- 状态上报频率建议 **5–10 Hz**（bink 侧有变化过滤，不会每次都调 LLM）。
- 指令带 `cmd_id`（UUID）；插件执行后在后续状态里回 `ack`。

## 1. 状态消息（插件 → bink）

```json
{
  "ts": 1726000000.0,
  "seq": 1234,
  "player": {
    "hp": 72, "max_hp": 100,
    "pos": [120.2, 48.0, -21.5],
    "grounded": true
  },
  "enemies": [
    {"id": 0, "name": "slime", "pos": [125.0, 48.0, -25.0], "hp": 30, "dist": 5.2}
  ],
  "items": [
    {"id": 7, "name": "bread", "pos": [121.0, 48.0, -20.0], "dist": 1.4}
  ],
  "biome": "forest",
  "ack": {"cmd_id": "5f2c...", "ok": true, "detail": ""}
}
```

- 字段可增减；bink 侧只读取白名单字段并压缩（`clean_state`）。
- `ack` 可选：只为响应上一条指令时出现。
- 建议 `ts` 用 Unix 秒；bink 用它在状态过期时判定「插件断连」。

## 2. 指令消息（bink → 插件）

```json
{"cmd_id": "5f2c-...", "action": "move_towards", "target_id": 0, "duration": 1.0}
```

动作白名单（唯一合法集合，见 `game/action_set.py`）：

| action | 参数 | 含义 |
| --- | --- | --- |
| `move_left` / `move_right` / `move_up` / `move_down` | `duration` | 移动 N 秒 |
| `jump` | — | 跳跃 |
| `attack` | — | 攻击最近的敌人 |
| `move_towards` | `target_id` | 朝指定敌人移动 |
| `wait` | `duration` | 原地等待 |

> 禁止出现 `mouse_x` / `mouse_y` / `key` 这类原始输入。

## 3. ack 消息

插件执行完一条指令后，在下一次状态里带上：

```json
"ack": {"cmd_id": "5f2c-...", "ok": false, "detail": "target not found"}
```

- `ok=true`：执行成功。
- `ok=false`：失败，`detail` 说明原因。
- bink 用它形成「执行反馈闭环」，并写入 `game/metrics` 日志。

## 4. 断连与心跳

- 插件每帧/定时上报；bink 若超过 `state_timeout`（默认 3s）收不到新状态，判定为断连：
  - 暂停决策（不再调用 LLM）；
  - 状态标记「插件断连」；
  - 恢复上报后自动继续。
- 插件侧建议实现：游戏暂停/切场景时也保持心跳（可上报 `{"ts":...,"paused":true}`）。

## 5. 示例：file 模式最小约定

```
<bink>/game/io/bink_state.json     # 插件写，bink 读
<bink>/game/io/bink_cmd.json       # bink 写，插件读
```

插件每 100–200ms 覆盖写状态；轮询命令文件，执行后清空并在下一状态回 ack。
