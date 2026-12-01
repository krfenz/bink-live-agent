"""KataCR 移植数据（规范化到 bink 命名）——对战 AI 的卡牌/单位数据源。

从参考项目 KataCR 的常量移植而来（``constants/card_list.py`` / ``label_list.py`` /
``state_list.py``），命名统一到 bink 约定：

* 连字符 -> 下划线（``hog-rider`` -> ``hog_rider``）；
* 进化卡 ``-evolution`` -> ``_ev1``（``archers-evolution`` -> ``archers_ev1``）；
* 少数拆分单位做别名对齐（``phoenix-big`` -> ``phoenix_large``，
  ``elixir-golem-big`` -> ``elixir_golem_large``，``mini-pekka`` -> ``minipekka``）；
* 进化**单位**（KataCR 里单独一类）归一为其基础单位（bink 的检测器只有基础单位）。

用途：给 :mod:`card_registry` 补齐 crbot 缺的卡（进化卡 / mini_pekka）、
给 :mod:`belief` 的对手出牌反推提供权威的「单位 -> 卡牌 / 花费 / 对空」数据。
纯数据 + 纯函数，无 AI、无第三方依赖。
"""

from __future__ import annotations

import re

CARD_ALIAS: dict[str, str] = {'mini_pekka': 'minipekka'}

UNIT_ALIAS: dict[str, str] = {'elixir_golem_big': 'elixir_golem_large',
 'elixir_golem_mid': 'elixir_golem_medium',
 'hungry_dragon': 'baby_dragon',
 'mini_pekka': 'minipekka',
 'phoenix_big': 'phoenix_large'}

#: 卡牌花费（圣水），来自 KataCR ``elixir2card``（仅正值）。
CARD_COSTS: dict[str, int] = {'archer_queen': 5,
 'archers': 3,
 'archers_ev1': 3,
 'arrows': 3,
 'baby_dragon': 4,
 'balloon': 5,
 'bandit': 3,
 'barbarian_barrel': 2,
 'barbarian_hut': 6,
 'barbarians': 5,
 'barbarians_ev1': 5,
 'bats': 2,
 'bats_ev1': 2,
 'battle_healer': 4,
 'battle_ram': 4,
 'battle_ram_ev1': 4,
 'bomb_tower': 4,
 'bomber': 2,
 'bomber_ev1': 2,
 'bowler': 5,
 'cannon': 3,
 'cannon_cart': 5,
 'clone': 3,
 'dark_prince': 4,
 'dart_goblin': 3,
 'earthquake': 3,
 'electro_dragon': 5,
 'electro_giant': 7,
 'electro_spirit': 1,
 'electro_wizard': 4,
 'elite_barbarians': 6,
 'elixir_collector': 6,
 'elixir_golem': 3,
 'executioner': 5,
 'fire_spirit': 1,
 'fireball': 4,
 'firecracker': 3,
 'firecracker_ev1': 3,
 'fisherman': 3,
 'flying_machine': 4,
 'freeze': 4,
 'furnace': 4,
 'giant': 5,
 'giant_skeleton': 6,
 'giant_snowball': 2,
 'goblin_barrel': 3,
 'goblin_cage': 4,
 'goblin_drill': 4,
 'goblin_gang': 3,
 'goblin_giant': 6,
 'goblin_hut': 5,
 'goblins': 2,
 'golden_knight': 4,
 'golem': 8,
 'graveyard': 5,
 'guards': 3,
 'heal_spirit': 1,
 'hog_rider': 4,
 'hunter': 4,
 'ice_golem': 2,
 'ice_spirit': 1,
 'ice_spirit_ev1': 1,
 'ice_wizard': 3,
 'inferno_dragon': 4,
 'inferno_tower': 5,
 'knight': 3,
 'knight_ev1': 3,
 'lava_hound': 7,
 'lightning': 6,
 'little_prince': 3,
 'lumberjack': 4,
 'magic_archer': 4,
 'mega_knight': 7,
 'mega_minion': 3,
 'mighty_miner': 4,
 'miner': 3,
 'minion_horde': 5,
 'minions': 3,
 'minipekka': 4,
 'monk': 5,
 'mortar': 4,
 'mortar_ev1': 4,
 'mother_witch': 4,
 'musketeer': 4,
 'night_witch': 4,
 'pekka': 7,
 'phoenix': 4,
 'poison': 4,
 'prince': 5,
 'princess': 3,
 'rage': 2,
 'ram_rider': 5,
 'rascals': 5,
 'rocket': 6,
 'royal_delivery': 3,
 'royal_ghost': 3,
 'royal_giant': 6,
 'royal_giant_ev1': 6,
 'royal_hogs': 5,
 'royal_recruits': 7,
 'royal_recruits_ev1': 7,
 'skeleton_army': 3,
 'skeleton_barrel': 3,
 'skeleton_dragons': 4,
 'skeleton_king': 4,
 'skeletons': 1,
 'skeletons_ev1': 1,
 'sparky': 6,
 'spear_goblins': 2,
 'tesla': 4,
 'tesla_ev1': 4,
 'the_log': 2,
 'three_musketeers': 9,
 'tombstone': 3,
 'tornado': 3,
 'valkyrie': 4,
 'valkyrie_ev1': 4,
 'wall_breakers': 2,
 'wall_breakers_ev1': 2,
 'witch': 5,
 'wizard': 5,
 'x_bow': 6,
 'zap': 2,
 'zap_ev1': 2,
 'zappies': 4}

#: 单位 -> 可能由哪些卡召唤（多对一，如 ``skeleton`` -> skeletons / skeleton_army）。
UNIT2CARDS: dict[str, tuple[str, ...]] = {'cannon': ('cannon',),
 'fireball': ('fireball',),
 'hog_rider': ('hog_rider',),
 'ice_golem': ('ice_golem',),
 'ice_spirit': ('ice_spirit', 'ice_spirit_ev1'),
 'musketeer': ('musketeer', 'three_musketeers'),
 'skeleton': ('skeletons', 'skeleton_army', 'skeletons_ev1'),
 'the_log': ('the_log',)}

#: 单位 -> 地面/空中（0 地面，1 空中），来自 KataCR ``unit2height``。
UNIT_HEIGHT: dict[str, int] = {'archer': 0,
 'archer_queen': 0,
 'arrows': 1,
 'axe': 1,
 'baby_dragon': 1,
 'balloon': 1,
 'bandit': 0,
 'barbarian': 0,
 'barbarian_barrel': 0,
 'barbarian_hut': 0,
 'bat': 1,
 'battle_healer': 0,
 'battle_ram': 0,
 'bomb': 0,
 'bomb_tower': 0,
 'bomber': 0,
 'bowl': 0,
 'bowler': 0,
 'cannon': 0,
 'cannon_cart': 0,
 'clone': 1,
 'dark_prince': 0,
 'dart_goblin': 0,
 'dirt': 0,
 'earthquake': 0,
 'electro_dragon': 1,
 'electro_giant': 0,
 'electro_spirit': 0,
 'electro_wizard': 0,
 'elite_barbarian': 0,
 'elixir_collector': 0,
 'elixir_golem_large': 0,
 'elixir_golem_medium': 0,
 'elixir_golem_small': 0,
 'executioner': 0,
 'fire_spirit': 0,
 'fireball': 1,
 'firecracker': 0,
 'fisherman': 0,
 'flying_machine': 1,
 'freeze': 1,
 'furnace': 0,
 'giant': 0,
 'giant_skeleton': 0,
 'giant_snowball': 1,
 'goblin': 0,
 'goblin_barrel': 1,
 'goblin_brawler': 0,
 'goblin_cage': 0,
 'goblin_drill': 0,
 'goblin_giant': 0,
 'goblin_hut': 0,
 'golden_knight': 0,
 'golem': 0,
 'golemite': 0,
 'graveyard': 0,
 'guard': 0,
 'heal_spirit': 0,
 'hog': 0,
 'hog_rider': 0,
 'hunter': 0,
 'ice_golem': 0,
 'ice_spirit': 0,
 'ice_wizard': 0,
 'inferno_dragon': 1,
 'inferno_tower': 0,
 'king_tower': 0,
 'knight': 0,
 'lava_hound': 1,
 'lava_pup': 1,
 'lightning': 1,
 'lumberjack': 0,
 'magic_archer': 0,
 'mega_knight': 0,
 'mega_minion': 1,
 'mighty_miner': 0,
 'miner': 0,
 'minion': 1,
 'minipekka': 0,
 'monk': 0,
 'mortar': 0,
 'mother_witch': 0,
 'musketeer': 0,
 'night_witch': 0,
 'pekka': 0,
 'phoenix_egg': 0,
 'phoenix_large': 1,
 'phoenix_small': 1,
 'poison': 1,
 'prince': 0,
 'princess': 0,
 'queen_tower': 0,
 'rage': 1,
 'ram_rider': 0,
 'rascal_boy': 0,
 'rascal_girl': 0,
 'rocket': 1,
 'royal_delivery': 1,
 'royal_ghost': 0,
 'royal_giant': 0,
 'royal_hog': 0,
 'royal_recruit': 0,
 'skeleton': 0,
 'skeleton_barrel': 1,
 'skeleton_dragon': 1,
 'skeleton_king': 0,
 'sparky': 0,
 'spear_goblin': 0,
 'tesla': 0,
 'the_log': 0,
 'tombstone': 0,
 'tornado': 1,
 'valkyrie': 0,
 'wall_breaker': 0,
 'witch': 0,
 'wizard': 0,
 'x_bow': 0,
 'zap': 1,
 'zappy': 0}

#: 空中单位集合（height 表 + 飞行名单并集）。
AIR_UNITS: frozenset[str] = frozenset(['arrows',
 'axe',
 'baby_dragon',
 'balloon',
 'bat',
 'clone',
 'electro_dragon',
 'fireball',
 'flying_machine',
 'freeze',
 'giant_snowball',
 'goblin_ball',
 'goblin_barrel',
 'inferno_dragon',
 'lava_hound',
 'lava_pup',
 'lightning',
 'mega_minion',
 'minion',
 'phoenix_large',
 'phoenix_small',
 'poison',
 'rage',
 'rocket',
 'royal_delivery',
 'skeleton_barrel',
 'skeleton_dragon',
 'tornado',
 'zap'])

#: 地面单位集合。
GROUND_UNITS: frozenset[str] = frozenset(['archer',
 'archer_queen',
 'balloon',
 'bandit',
 'barbarian',
 'barbarian_barrel',
 'barbarian_hut',
 'battle_healer',
 'battle_ram',
 'bomb',
 'bomb_tower',
 'bomber',
 'bowler',
 'cannon',
 'cannon_cart',
 'clone',
 'dark_prince',
 'dart_goblin',
 'dirt',
 'earthquake',
 'electro_dragon',
 'electro_giant',
 'electro_spirit',
 'electro_wizard',
 'elite_barbarian',
 'elixir_collector',
 'elixir_golem_large',
 'elixir_golem_medium',
 'elixir_golem_small',
 'executioner',
 'fire_spirit',
 'firecracker',
 'fisherman',
 'freeze',
 'furnace',
 'giant',
 'giant_skeleton',
 'goblin',
 'goblin_brawler',
 'goblin_cage',
 'goblin_drill',
 'goblin_giant',
 'goblin_hut',
 'golden_knight',
 'golem',
 'golemite',
 'graveyard',
 'guard',
 'heal_spirit',
 'hog',
 'hog_rider',
 'hunter',
 'ice_golem',
 'ice_spirit',
 'ice_wizard',
 'inferno_tower',
 'knight',
 'lava_hound',
 'lava_pup',
 'little_prince',
 'lumberjack',
 'magic_archer',
 'mega_knight',
 'mighty_miner',
 'miner',
 'minipekka',
 'monk',
 'mortar',
 'mother_witch',
 'musketeer',
 'night_witch',
 'pekka',
 'phoenix_egg',
 'poison',
 'prince',
 'princess',
 'rage',
 'ram_rider',
 'rascal_boy',
 'rascal_girl',
 'royal_delivery',
 'royal_ghost',
 'royal_giant',
 'royal_guardian',
 'royal_hog',
 'royal_recruit',
 'skeleton',
 'skeleton_king',
 'skeleton_king_skill',
 'sparky',
 'spear_goblin',
 'tesla',
 'tesla_evolution_shock',
 'the_log',
 'tombstone',
 'valkyrie',
 'wall_breaker',
 'witch',
 'wizard',
 'x_bow',
 'zappy'])

#: 塔单位（公主塔 / 国王塔 / 加农炮塔 / 匕首公爵夫人塔）。
TOWER_UNITS: frozenset[str] = frozenset(['cannoneer_tower', 'dagger_duchess_tower', 'king_tower', 'queen_tower'])

#: 法术单位（含落地生效的法术）。
SPELL_UNITS: frozenset[str] = frozenset(['arrows',
 'clone',
 'earthquake',
 'fireball',
 'freeze',
 'giant_snowball',
 'goblin_barrel',
 'graveyard',
 'lightning',
 'poison',
 'rage',
 'rocket',
 'skeleton_king_skill',
 'tesla_evolution_shock',
 'tornado',
 'zap'])

#: 非单位「物件」（斧头/炸弹/尘土等）。
OBJECT_UNITS: frozenset[str] = frozenset(['axe', 'bomb', 'dirt', 'goblin_ball'])

#: 带第二条血条的单位（骷髅王/匕首公爵夫人）。
BAR2_UNITS: frozenset[str] = frozenset(['dagger_duchess_tower_bar', 'skeleton_king_bar'])


def norm(name: str) -> str:
    """把任意来源的卡/单位名规范化到 bink 命名（连字符 -> 下划线，进化 -> _ev1）。"""
    n = str(name or "").replace("-", "_")
    n = re.sub(r"_evolution$", "_ev1", n)
    return CARD_ALIAS.get(n, n)


def norm_unit(name: str) -> str:
    """单位名规范化（进化单位归一到基础单位）。"""
    n = str(name or "").replace("-", "_")
    n = re.sub(r"_evolution$", "", n)
    return UNIT_ALIAS.get(n, n)


def cost(card: str) -> int | None:
    """卡牌圣水花费；未知返回 None。"""
    v = CARD_COSTS.get(norm(card))
    return int(v) if v else None


def is_air(unit: str) -> bool:
    """该单位是否空中单位。"""
    u = norm_unit(unit)
    if u in AIR_UNITS:
        return True
    if u in GROUND_UNITS:
        return False
    return UNIT_HEIGHT.get(u, 0) == 1


def cards_of_unit(unit: str) -> tuple[str, ...]:
    """某单位可能由哪些卡召唤（含进化卡）。"""
    return UNIT2CARDS.get(norm_unit(unit), ())


def is_spell_unit(unit: str) -> bool:
    return norm_unit(unit) in SPELL_UNITS


def is_object_unit(unit: str) -> bool:
    return norm_unit(unit) in OBJECT_UNITS


def is_tower_unit(unit: str) -> bool:
    return norm_unit(unit) in TOWER_UNITS


def known_cards() -> frozenset[str]:
    return frozenset(CARD_COSTS)


# ---------------------------------------------------------------------------
# 参考（服务器训练）索引表 —— **一切以训练为准**
#
# 服务器训出的 StARformer 权重里：
# * ``cls_emb`` 用参考 ``label_list.unit_list`` 的 **155 序**；
# * ``card_g`` / ``card_l`` 用**牌组局部**的 **11 序**（下标 0 是 ``empty`` 之外的
#   牌组卡，空位 = ``REF_EMPTY_CARD_INDEX``）。
#
# bink 自己的 ``sar.unit_index()``（crbot 97 序，字母序）与 ``sar.card_index()``
# （139 张全局序）**与训练侧不同**，直接喂进去会让单位/卡牌身份全错
# （``model_ref`` 里还会 ``clamp`` 到词表末尾，等于把所有卡看成同一张）。
# 故 ``sar.build_feature_ref`` 一律走下面这两张表。
# ---------------------------------------------------------------------------

#: 参考 ``katacr/constants/label_list.py::unit_list``（155 项，训练侧顺序）。
REF_UNIT_LIST: tuple[str, ...] = (
    'king-tower', 'queen-tower', 'cannoneer-tower', 'dagger-duchess-tower',
    'dagger-duchess-tower-bar', 'tower-bar', 'king-tower-bar', 'bar', 'bar-level',
    'clock', 'emote', 'text', 'elixir', 'selected', 'skeleton-king-bar', 'skeleton',
    'skeleton-evolution', 'electro-spirit', 'fire-spirit', 'ice-spirit', 'heal-spirit',
    'goblin', 'spear-goblin', 'bomber', 'bat', 'bat-evolution', 'zap', 'giant-snowball',
    'ice-golem', 'barbarian-barrel', 'barbarian', 'barbarian-evolution', 'wall-breaker',
    'rage', 'the-log', 'archer', 'arrows', 'knight', 'knight-evolution', 'minion',
    'cannon', 'skeleton-barrel', 'firecracker', 'firecracker-evolution',
    'royal-delivery', 'royal-recruit', 'royal-recruit-evolution', 'tombstone',
    'mega-minion', 'dart-goblin', 'earthquake', 'elixir-golem-big', 'elixir-golem-mid',
    'elixir-golem-small', 'goblin-barrel', 'guard', 'clone', 'tornado', 'miner', 'dirt',
    'princess', 'ice-wizard', 'royal-ghost', 'bandit', 'fisherman', 'skeleton-dragon',
    'mortar', 'mortar-evolution', 'tesla', 'fireball', 'mini-pekka', 'musketeer',
    'goblin-cage', 'goblin-brawler', 'valkyrie', 'battle-ram', 'battle-ram-evolution',
    'bomb-tower', 'bomb', 'flying-machine', 'hog-rider', 'battle-healer', 'furnace',
    'zappy', 'baby-dragon', 'dark-prince', 'freeze', 'poison', 'hunter', 'goblin-drill',
    'electro-wizard', 'inferno-dragon', 'phoenix-big', 'phoenix-egg', 'phoenix-small',
    'magic-archer', 'lumberjack', 'night-witch', 'mother-witch', 'hog', 'golden-knight',
    'skeleton-king', 'mighty-miner', 'rascal-boy', 'rascal-girl', 'giant', 'goblin-hut',
    'inferno-tower', 'wizard', 'royal-hog', 'witch', 'balloon', 'prince',
    'electro-dragon', 'bowler', 'executioner', 'axe', 'cannon-cart', 'ram-rider',
    'graveyard', 'archer-queen', 'monk', 'royal-giant', 'royal-giant-evolution',
    'elite-barbarian', 'rocket', 'barbarian-hut', 'elixir-collector', 'giant-skeleton',
    'lightning', 'goblin-giant', 'x-bow', 'sparky', 'pekka', 'electro-giant',
    'mega-knight', 'lava-hound', 'lava-pup', 'golem', 'golemite', 'little-prince',
    'royal-guardian', 'archer-evolution', 'ice-spirit-evolution', 'valkyrie-evolution',
    'bomber-evolution', 'wall-breaker-evolution', 'evolution-symbol', 'mirror',
    'tesla-evolution', 'goblin-ball', 'skeleton-king-skill', 'tesla-evolution-shock',
    'ice-spirit-evolution-symbol', 'zap-evolution',
)

#: 训练牌组（fast_hog 2.6）的**局部卡索引表**：下标即模型 ``card_g``/``card_l`` 的词表下标。
#: 来源：KataCR ``Clash-Royale-Detection-Dataset/images/card_classification`` 目录序
#: （``classification/train.py`` 用目录名建 ``card_list``，``EMPTY_CARD_INDEX=1``）。
REF_CARD_LIST: tuple[str, ...] = (
    'cannon',                # 0
    'empty',                 # 1  <- REF_EMPTY_CARD_INDEX
    'fireball',              # 2
    'hog-rider',             # 3
    'ice-golem',             # 4
    'ice-spirit',            # 5
    'ice-spirit-evolution',  # 6
    'musketeer',             # 7
    'skeletons',             # 8
    'skeletons-evolution',   # 9
    'the-log',               # 10
)

#: 空位/未知卡的索引（对齐参考 ``katacr/classification/train.py::EMPTY_CARD_INDEX``）。
REF_EMPTY_CARD_INDEX: int = 1


def _build_ref_unit_index() -> dict[str, int]:
    """参考 155 序 -> 查表用索引。

    每个名字登记**两个**键：
    * 原样（连字符 -> 下划线），如 ``phoenix_big``；
    * 经 :func:`norm_unit` 归一（含 bink 别名 / 进化单位归一），如 ``phoenix_large``。

    因为 bink 的检测器输出的是**归一后**的名字（``norm_unit``），只登记原样会漏掉
    ``phoenix_large`` / ``elixir_golem_large`` / ``minipekka`` 这类别名单位。
    ``setdefault`` 保证先出现者胜（如 ``skeleton`` 保持基础单位的下标 15，
    不会被 ``skeleton-evolution`` 覆盖）。
    """
    out: dict[str, int] = {}
    for i, name in enumerate(REF_UNIT_LIST):
        out.setdefault(name.replace('-', '_'), i)
        out.setdefault(norm_unit(name), i)
    return out


def _build_ref_card_index() -> dict[str, int]:
    out: dict[str, int] = {}
    for i, name in enumerate(REF_CARD_LIST):
        if i == REF_EMPTY_CARD_INDEX:
            continue
        out.setdefault(norm(name), i)
    return out


#: 单位名（bink 命名）-> 参考 155 序下标。
REF_UNIT_INDEX: dict[str, int] = _build_ref_unit_index()
#: 卡名（bink 命名）-> 训练牌组局部下标。
REF_CARD_INDEX: dict[str, int] = _build_ref_card_index()


def ref_unit_index(unit: str) -> int | None:
    """单位名 -> 参考 155 序下标；**不在训练词表里返回 None**（调用方应跳过该单位）。

    不返回 0 兜底：0 在参考里是 ``king-tower``，兜底会把未知单位伪装成国王塔。
    """
    if not unit:
        return None
    return REF_UNIT_INDEX.get(norm_unit(unit))


def ref_card_index(card: str) -> int:
    """卡名 -> 训练牌组局部下标；空/未知/非本牌组的卡返回 ``REF_EMPTY_CARD_INDEX``。"""
    if not card:
        return REF_EMPTY_CARD_INDEX
    return REF_CARD_INDEX.get(norm(card), REF_EMPTY_CARD_INDEX)
