using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using BepInEx;
using BepInEx.Configuration;
using BepInEx.Logging;
using UnityEngine;

namespace BinkBridge
{
    /// <summary>
    /// BinkBridge —— 游戏与 bink 之间的桥。
    ///
    /// 两个职责：
    ///   1) 读取游戏内部数据，写成结构化 JSON（状态文件）；
    ///   2) 轮询命令文件，把受限指令映射成游戏内部动作，并回 ack。
    ///
    /// 只传结构化数据，不传图片；动作只能是白名单里的高层动作，不暴露原始键鼠。
    /// 具体游戏的取数/执行逻辑在 CollectState() / ExecuteAction() 里补 TODO。
    /// </summary>
    [BepInPlugin(PluginGuid, PluginName, PluginVersion)]
    public class BinkBridgePlugin : BaseUnityPlugin
    {
        public const string PluginGuid = "bink.bridge";
        public const string PluginName = "BinkBridge";
        public const string PluginVersion = "1.0.0";

        // ---------------- 配置 ----------------
        private ConfigEntry<string> _stateFile;
        private ConfigEntry<string> _commandFile;
        private ConfigEntry<int> _pollIntervalMs;
        private ConfigEntry<bool> _verbose;

        private ManualLogSource _log;
        private float _timer;
        private string _lastCommandRaw = "";
        private AckState _pendingAck;

        private void Awake()
        {
            _log = Logger;
            var dir = Path.Combine(Paths.GameRootPath, "bink_io");
            Directory.CreateDirectory(dir);

            _stateFile = Config.Bind("IO", "StateFile",
                Path.Combine(dir, "bink_state.json"), "状态文件（插件写，bink 读）");
            _commandFile = Config.Bind("IO", "CommandFile",
                Path.Combine(dir, "bink_cmd.json"), "命令文件（bink 写，插件读）");
            _pollIntervalMs = Config.Bind("IO", "PollIntervalMs", 100,
                "轮询命令/写状态的间隔（毫秒）");
            _verbose = Config.Bind("Debug", "Verbose", false, "打印详细日志");

            _log.LogInfo($"[BinkBridge] ready. state={_stateFile.Value} cmd={_commandFile.Value}");
        }

        private void Update()
        {
            _timer += Time.unscaledDeltaTime * 1000f;
            if (_timer < _pollIntervalMs.Value) return;
            _timer = 0f;

            try
            {
                PollCommand();
                WriteState();
            }
            catch (Exception e)
            {
                _log.LogError($"[BinkBridge] {e}");
            }
        }

        // ============================================================ 状态上报
        private void WriteState()
        {
            var state = CollectState();          // TODO: 各游戏实现
            state.ts = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;
            state.seq++;
            state.ack = _pendingAck;             // 把上一条指令的结果带上
            _pendingAck = null;

            var json = JsonUtility.ToJson(state);
            AtomicWrite(_stateFile.Value, json);
            if (_verbose.Value) _log.LogInfo($"[BinkBridge] state {json}");
        }

        private GameState CollectState()
        {
            // TODO: 从你的游戏里读取真实数据，示例：
            //   var player = FindObjectOfType<PlayerController>();
            //   state.player.pos = new[] { player.transform.position.x, ... };
            var state = new GameState
            {
                player = new PlayerState
                {
                    hp = 100, max_hp = 100,
                    pos = new[] { 0f, 0f, 0f },
                    grounded = true
                },
                enemies = new List<EnemyState>(),
                items = new List<ItemState>(),
                biome = "unknown"
            };

            // 示例：把敌人列表填进去（含到玩家的距离，bink 侧会用到）
            // foreach (var e in EnemyRegistry.All)
            //     state.enemies.Add(new EnemyState {
            //         id = e.id, name = e.name,
            //         pos = new[] { e.pos.x, e.pos.y, e.pos.z },
            //         hp = e.hp,
            //         dist = Vector3.Distance(player.transform.position, e.pos)
            //     });

            return state;
        }

        // ============================================================ 指令执行
        private void PollCommand()
        {
            var path = _commandFile.Value;
            if (!File.Exists(path)) return;
            string raw = File.ReadAllText(path, Encoding.UTF8).Trim();
            if (raw.Length == 0 || raw == _lastCommandRaw) return;
            _lastCommandRaw = raw;

            CommandMsg cmd;
            try { cmd = JsonUtility.FromJson<CommandMsg>(raw); }
            catch (Exception e)
            {
                _pendingAck = new AckState { cmd_id = "", ok = false, detail = "bad json: " + e.Message };
                return;
            }

            bool ok = false;
            string detail = "";
            try
            {
                ok = ExecuteAction(cmd);        // TODO: 各游戏实现
            }
            catch (Exception e)
            {
                detail = e.Message;
            }

            _pendingAck = new AckState { cmd_id = cmd.cmd_id, ok = ok, detail = detail };
            if (_verbose.Value) _log.LogInfo($"[BinkBridge] cmd {cmd.action} ok={ok} {detail}");

            // 处理完清空命令文件，避免重复执行
            try { File.WriteAllText(path, ""); } catch { }
        }

        /// <summary>把高层动作映射成游戏内部调用。返回是否成功。</summary>
        private bool ExecuteAction(CommandMsg cmd)
        {
            switch (cmd.action)
            {
                case "move_left":  return Move(-1f, 0f, cmd.duration);
                case "move_right": return Move( 1f, 0f, cmd.duration);
                case "move_up":    return Move( 0f, 1f, cmd.duration);
                case "move_down":  return Move( 0f,-1f, cmd.duration);
                case "jump":       return Jump();
                case "attack":     return Attack(cmd.target_id);
                case "move_towards": return MoveTowards(cmd.target_id);
                case "wait":       return true;
                default:           return false;   // 超纲动作拒绝执行
            }
        }

        // TODO: 以下是各游戏的具体实现，先留空返回 false。
        private bool Move(float dx, float dy, float duration) { return false; }
        private bool Jump() { return false; }
        private bool Attack(int targetId) { return false; }
        private bool MoveTowards(int targetId) { return false; }

        // ============================================================ 工具
        private static void AtomicWrite(string path, string content)
        {
            var tmp = path + ".tmp";
            File.WriteAllText(tmp, content, Encoding.UTF8);
            if (File.Exists(path)) File.Delete(path);
            File.Move(tmp, path);
        }

        // ============================================================ 数据模型
        [Serializable] public class GameState
        {
            public double ts;
            public long seq;
            public PlayerState player;
            public List<EnemyState> enemies;
            public List<ItemState> items;
            public string biome;
            public AckState ack;
        }

        [Serializable] public class PlayerState
        {
            public float hp;
            public float max_hp;
            public float[] pos;
            public bool grounded;
        }

        [Serializable] public class EnemyState
        {
            public int id;
            public string name;
            public float[] pos;
            public float hp;
            public float dist;
        }

        [Serializable] public class ItemState
        {
            public int id;
            public string name;
            public float[] pos;
            public float dist;
        }

        [Serializable] public class CommandMsg
        {
            public string cmd_id;
            public string action;
            public int target_id;
            public float duration;
        }

        [Serializable] public class AckState
        {
            public string cmd_id;
            public bool ok;
            public string detail;
        }
    }
}
