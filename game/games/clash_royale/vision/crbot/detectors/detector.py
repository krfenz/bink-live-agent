import os
import time
from copy import deepcopy

from loguru import logger

from ..constants import MODELS_DIR
from .card_detector import CardDetector
from .number_detector import NumberDetector
from .screen_detector import ScreenDetector
from .unit_detector import UnitDetector
from ..namespaces import State
from ..errors import WikifiedError


class Detector:
    DECK_SIZE = 8

    def __init__(self, cards):
        if len(cards) != self.DECK_SIZE:
            raise WikifiedError(
                "005", f"You must specify all {self.DECK_SIZE} of your cards"
            )

        self.cards = deepcopy(cards)

        self.card_detector = CardDetector(self.cards)
        self.number_detector = NumberDetector()
        self.unit_detector = UnitDetector(
            os.path.join(MODELS_DIR, "units_M_480x352.onnx"), self.cards
        )
        self.screen_detector = ScreenDetector()

    def run(self, image) -> State | None:
        logger.debug("Setting state...")
        retries = 3
        for attempt in range(retries):
            try:
                cards, ready = self.card_detector.run(image)
                allies, enemies = self.unit_detector.run(image)
                numbers = self.number_detector.run(image)
                screen = self.screen_detector.run(image)

                state = State(allies, enemies, numbers, cards, ready, screen)
                return state
            except Exception as e:
                logger.error(
                    f"Detection failed on attempt {attempt + 1}: {str(e)}"
                )
                if attempt < retries - 1:
                    time.sleep(1)

        logger.error("All detection attempts failed.")
        return None
