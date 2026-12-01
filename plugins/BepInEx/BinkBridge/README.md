# BinkBridge（BepInEx 插件骨架）

Unity 游戏用的 BepInEx 插件，负责两件事：

1. 把游戏状态写成结构化 JSON（`bink_state.json`）
2. 轮询命令文件（`bink_cmd.json`），把受限指令映射成游戏内部动作并回 ack

**只传结构化数据，不传图片；动作只能是白名单里的高层动作。**

## 目录

```
BinkBridge/
├── BinkBridge.cs        # 插件主逻辑（在 CollectState / ExecuteAction 里补 TODO）
├── BinkBridge.csproj    # 参考工程文件
└── README.md
```

## 编译

1. 安装 [BepInEx 5.x](https://github.com/BepInEx/BepInEx)（Unity Mono）或 BepInEx 6（IL2CPP）。
2. 用 `BinkBridge.csproj` 编译，把生成的 `BinkBridge.dll` 放进
   `<游戏目录>/BepInEx/plugins/`。
3. 启动游戏，会在 `<游戏目录>/bink_io/` 生成 `bink_state.json` / `bink_cmd.json`。

## 接入 bink

`bink/config.yaml`：

```yaml
game:
  enable: true
  state_source: "file"          # 与插件一致
  state_path: "<游戏目录>/bink_io/bink_state.json"
  executor: "plugin"
  plugin_mode: "file"
  plugin_path: "<游戏目录>/bink_io/bink_cmd.json"
```

或 socket 模式（`state_source: socket` + `plugin_mode: socket`，端口见协议文档）。

## 要补的地方

打开 `BinkBridge.cs`，只有两处是 TODO：

- `CollectState()`：从你的游戏读玩家/敌人/物品数据。
- `Move / Jump / Attack / MoveTowards`：把动作映射到游戏内部函数。

其余（IO、ack、原子写、轮询、协议解析）都已实现。

协议细节见 `bink/game/protocol.md`。
