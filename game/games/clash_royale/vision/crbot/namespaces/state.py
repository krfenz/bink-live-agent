from dataclasses import dataclass
from typing import List, Tuple

from .cards import Card
from .numbers import Numbers
from .screens import Screen
from .units import UnitDetection


@dataclass
class State:
    allies: List[UnitDetection]
    enemies: List[UnitDetection]
    numbers: Numbers
    cards: Tuple[Card, Card, Card, Card]
    ready: List[int]
    screen: Screen
