"""bink 通用 UI 层：屏幕感知、界面元素、动作原语、世界模型。

与具体游戏解耦——皇室战争只是挂在上面的一个「领域技能」。分阶段落地：

* ``perception``  屏幕聚类（感知哈希，稳定界面 id）
* ``elements``    界面元素检测 + 元素记忆
* ``actions``     通用动作原语（tap/swipe/scroll/fling/long_press/back）
* ``transitions`` 转移日志（学习闭环的燃料）
* ``graph``       界面图（节点/边/寻路）——世界模型
* ``navigator``   恢复策略（寻路 → 安全探索 → 卡住求助）
* ``observer``    把上面几件组装起来，给主循环调用的轻量观察者
"""
