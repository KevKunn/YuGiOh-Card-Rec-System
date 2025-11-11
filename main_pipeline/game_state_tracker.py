import json
import os
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import time


@dataclass
class CardInstance:
    name: str
    card_type: str
    atk: Optional[int]
    def_: Optional[int]
    position: Tuple[float, float]
    is_face_up: bool
    confidence: float
    player: str


@dataclass
class GameState:
    player_a_cards: List[CardInstance]
    player_b_cards: List[CardInstance]
    timestamp: float

    def __post_init__(self):
        self.player_a_total = len(self.player_a_cards)
        self.player_b_total = len(self.player_b_cards)


class GameStateTracker:
    def __init__(self, cards_db_path: str = "resources/all_cards.json",
                 field_split_ratio: float = 0.5, log_interval: float = 2.0):

        self.field_split_ratio = field_split_ratio
        self.log_interval = log_interval
        self.cards_db = {}
        self.cards_by_name = {}
        self.current_state: Optional[GameState] = None
        self.previous_state: Optional[GameState] = None
        self.last_log_time = 0.0

        self._load_cards_database(cards_db_path)

    def _load_cards_database(self, path):
        # Load card database JSON
        if not os.path.exists(path):
            print(f"Warning: Cards database not found")
            return

        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Handle different JSON formats
        if 'data' in data:
            cards_list = data['data']
        elif 'id' in data:
            cards_list = [data]
        else:
            return

        # Build lookup dictionaries
        for card in cards_list:
            card_id = str(card['id'])
            self.cards_db[card_id] = {
                'id': card['id'],
                'name': card['name'],
                'type': card.get('type', 'Unknown'),
                'humanReadableCardType': card.get('humanReadableCardType', 'Unknown'),
                'atk': card.get('atk', None),
                'def': card.get('def', None),
            }
            self.cards_by_name[card['name']] = self.cards_db[card_id]

    def update_game_state(self, extracted_cards: List, classifications: List, frame_height: int) -> bool:
        # Build new game state from current detections
        if not extracted_cards:
            new_state = GameState(player_a_cards=[], player_b_cards=[], timestamp=time.time())
        else:
            card_instances = self._process_detections(extracted_cards, classifications, frame_height)
            player_a_cards = [card for card in card_instances if card.player == "Player A"]
            player_b_cards = [card for card in card_instances if card.player == "Player B"]
            new_state = GameState(player_a_cards=player_a_cards, player_b_cards=player_b_cards, timestamp=time.time())

        # Check if anything changed
        state_changed = self._has_state_changed(new_state)
        self.previous_state = self.current_state
        self.current_state = new_state
        return state_changed

    def _process_detections(self, extracted_cards: List, classifications: List, frame_height: int) -> List[CardInstance]:
        # Convert raw detections into card instances
        card_instances = []
        field_split_y = frame_height * self.field_split_ratio

        for i, (card_image, confidence, box_points, class_id) in enumerate(extracted_cards):
            center_x = np.mean(box_points[:, 0])
            center_y = np.mean(box_points[:, 1])

            # Determine player based on field position
            player = "Player B" if center_y < field_split_y else "Player A"

            # Check if face-up or face-down
            is_face_up = (class_id == 0)
            card_name = "[Face-down Card]"
            card_type = "Face-Down"
            atk = None
            def_ = None

            # Card info for face-up cards
            if is_face_up and classifications and i < len(classifications) and classifications[i]:
                best_match = classifications[i][0]
                card_name = best_match[0]

                if card_name in self.cards_by_name:
                    card_info = self.cards_by_name[card_name]
                    card_type = card_info.get('humanReadableCardType', 'Unknown')
                    atk = card_info.get('atk')
                    def_ = card_info.get('def')

            card_instance = CardInstance(
                name=card_name,
                card_type=card_type,
                atk=atk,
                def_=def_,
                position=(center_x, center_y),
                is_face_up=is_face_up,
                confidence=confidence,
                player=player
            )
            card_instances.append(card_instance)

        return card_instances

    def _has_state_changed(self, new_state: GameState) -> bool:
        # Compare new state with current state
        if self.current_state is None:
            return True

        # Check if card counts changed
        if (len(new_state.player_a_cards) != len(self.current_state.player_a_cards) or
            len(new_state.player_b_cards) != len(self.current_state.player_b_cards)):
            return True

        # Check if card names changed
        def get_card_names(cards):
            return set(card.name for card in cards)

        current_a = get_card_names(self.current_state.player_a_cards)
        new_a = get_card_names(new_state.player_a_cards)
        current_b = get_card_names(self.current_state.player_b_cards)
        new_b = get_card_names(new_state.player_b_cards)

        return current_a != new_a or current_b != new_b

    def get_game_state_text(self) -> str:
        # Format game state as readable text
        if self.current_state is None:
            return "No game state available"

        lines = []
        lines.append(self._format_player_state("Player A", self.current_state.player_a_cards))
        lines.append(self._format_player_state("Player B", self.current_state.player_b_cards))
        return "\n".join(lines)

    def _format_player_state(self, player_name: str, cards: List[CardInstance]) -> str:
        # Format a single player's cards
        if not cards:
            return f"{player_name} has 0 cards"

        total_cards = len(cards)

        # Count by card type
        type_counts = {}
        for card in cards:
            card_type = card.card_type
            type_counts[card_type] = type_counts.get(card_type, 0) + 1

        summary = f"{player_name} has {total_cards} card{'s' if total_cards != 1 else ''}: "

        type_parts = [f"{count} {card_type}" for card_type, count in type_counts.items()]
        if type_parts:
            summary += ", ".join(type_parts) + ". "

        # List individual cards with stats
        card_details = []
        for card in cards:
            if card.atk is not None and card.def_ is not None:
                detail = f"{card.name} ({card.card_type}, {card.atk}, {card.def_})"
            elif card.atk is not None:
                detail = f"{card.name} ({card.card_type}, {card.atk}, -)"
            else:
                detail = f"{card.name} ({card.card_type}, -, -)"
            card_details.append(detail)

        return summary + ", ".join(card_details)

    def log_game_state_change(self):
        # Print game state changes at regular intervals
        if self.current_state is None:
            return

        current_time = time.time()
        if current_time - self.last_log_time < self.log_interval:
            return

        self.last_log_time = current_time
        print("\n" + "="*80)
        print("GAME STATE UPDATE")
        print("="*80)
        print(self.get_game_state_text())
        print("="*80 + "\n")

    def get_statistics(self) -> Dict:
        # Get summary statistics
        if self.current_state is None:
            return {}

        return {
            'player_a_total': self.current_state.player_a_total,
            'player_b_total': self.current_state.player_b_total,
            'total_cards': self.current_state.player_a_total + self.current_state.player_b_total,
            'timestamp': self.current_state.timestamp
        }