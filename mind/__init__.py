"""bink 的整合层：把聊天、游戏、控制接到一起。

P1 先实现「实时指挥」链路：
    IntentRouter -> CommandChannel -> GameController（优先于自主决策）
"""
