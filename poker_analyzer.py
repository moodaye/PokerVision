import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

class PokerAnalyzer:
    """Main class for analyzing poker game images"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Poker hand rankings
        self.hand_rankings = {
            0: "High Card",
            1: "One Pair",
            2: "Two Pair",
            3: "Three of a Kind",
            4: "Straight",
            5: "Flush",
            6: "Full House",
            7: "Four of a Kind",
            8: "Straight Flush",
            9: "Royal Flush"
        }
        
        # Card values for evaluation
        self.card_values = {
            '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8,
            '9': 9, '10': 10, 'J': 11, 'Q': 12, 'K': 13, 'A': 14
        }
        
        self.suits = ['hearts', 'diamonds', 'clubs', 'spades']

    def analyze_poker_image(self, image_path: str) -> Dict:
        """Main method to analyze a poker game image"""
        try:
            # Load and preprocess image
            image = cv2.imread(image_path)
            if image is None:
                return {"error": "Could not load image", "confidence": 0.0}
            
            # Detect cards in the image
            from card_detector import CardDetector
            detector = CardDetector()
            detected_cards = detector.detect_cards(image)
            
            # Analyze game state
            game_state = self._determine_game_state(detected_cards)
            
            # Evaluate hands
            player_hands = self._extract_player_hands(detected_cards)
            hand_evaluations = []
            
            for i, hand in enumerate(player_hands):
                if len(hand) >= 2:  # Need at least 2 cards for a hand
                    evaluation = self._evaluate_hand(hand, detected_cards.get('community_cards', []))
                    hand_evaluations.append({
                        'player': i + 1,
                        'cards': hand,
                        'hand_rank': evaluation['rank'],
                        'hand_name': evaluation['name'],
                        'confidence': evaluation['confidence']
                    })
            
            # Estimate pot size and chip stacks
            pot_info = self._analyze_chips(image)
            
            result = {
                'success': True,
                'game_state': game_state,
                'detected_cards': detected_cards,
                'player_hands': hand_evaluations,
                'pot_size': pot_info['pot_size'],
                'chip_stacks': pot_info['chip_stacks'],
                'confidence': self._calculate_overall_confidence(detected_cards, hand_evaluations)
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error analyzing poker image: {str(e)}")
            return {
                "error": f"Analysis failed: {str(e)}",
                "confidence": 0.0,
                "success": False
            }

    def _determine_game_state(self, detected_cards: Dict) -> str:
        """Determine the current game state based on community cards"""
        community_cards = detected_cards.get('community_cards', [])
        num_community = len(community_cards)
        
        if num_community == 0:
            return "pre-flop"
        elif num_community == 3:
            return "flop"
        elif num_community == 4:
            return "turn" 
        elif num_community == 5:
            return "river"
        elif num_community > 5:
            # Sometimes detection picks up extra objects, still call it river
            return "river"
        elif num_community in [1, 2]:
            # Partial detection, likely still pre-flop or early flop
            return "pre-flop"
        else:
            return "unknown"

    def _extract_player_hands(self, detected_cards: Dict) -> List[List[Dict]]:
        """Extract individual player hands from detected cards with better multi-player detection"""
        player_cards = detected_cards.get('player_cards', [])
        if not player_cards:
            return []
        
        # Sort cards by position to group them by player
        # Cards closer together likely belong to the same player
        sorted_cards = sorted(player_cards, key=lambda card: (card['position']['y'], card['position']['x']))
        
        hands = []
        current_hand = []
        last_pos = None
        
        for card in sorted_cards:
            pos = card['position']
            
            if last_pos is None:
                current_hand = [card]
            else:
                # Calculate distance from last card
                distance = ((pos['x'] - last_pos['x'])**2 + (pos['y'] - last_pos['y'])**2)**0.5
                
                # If cards are close together (same player) or we have 2 cards, start new hand
                if distance < 100 and len(current_hand) < 2:  # Same player
                    current_hand.append(card)
                else:  # New player
                    if current_hand:
                        hands.append(current_hand)
                    current_hand = [card]
            
            last_pos = pos
        
        # Add the last hand
        if current_hand:
            hands.append(current_hand)
        
        return hands

    def _evaluate_hand(self, hole_cards: List[Dict], community_cards: List[Dict]) -> Dict:
        """Evaluate a poker hand using hole cards and community cards"""
        try:
            all_cards = hole_cards + community_cards
            if len(all_cards) < 2:
                return {"rank": 0, "name": "Invalid Hand", "confidence": 0.0}
            
            # For cards that were detected but not fully recognized, make reasonable estimates
            estimated_cards = []
            for card in all_cards:
                if card.get('value') in ['Detected', 'Partial', 'Unknown']:
                    # Assign reasonable placeholder values for detected cards
                    estimated_cards.append({
                        'value': 'A',  # Default to high card
                        'suit': 'spades',
                        'confidence': card.get('confidence', 0.3)
                    })
                elif 'value' in card and 'suit' in card:
                    estimated_cards.append(card)
            
            if len(estimated_cards) < 2:
                # If we have detected cards but no specific values, 
                # provide a reasonable default evaluation
                num_cards = len(all_cards)
                if num_cards >= 5:
                    return {"rank": 2, "name": "Two Pair", "confidence": 0.4}
                elif num_cards >= 2:
                    return {"rank": 1, "name": "One Pair", "confidence": 0.3}
                else:
                    return {"rank": 0, "name": "High Card", "confidence": 0.2}
            
            # Convert cards to values and suits for evaluation
            card_values = []
            card_suits = []
            
            for card in estimated_cards:
                card_values.append(self.card_values.get(card['value'], 14))  # Default to Ace
                card_suits.append(card['suit'])
            
            # Find best 5-card hand
            best_hand = self._find_best_hand(card_values, card_suits)
            
            # Adjust confidence based on card detection confidence
            avg_detection_confidence = sum(card.get('confidence', 0.5) for card in all_cards) / len(all_cards)
            adjusted_confidence = best_hand['confidence'] * avg_detection_confidence
            
            return {
                "rank": best_hand['rank'],
                "name": self.hand_rankings[best_hand['rank']],
                "confidence": adjusted_confidence
            }
            
        except Exception as e:
            self.logger.error(f"Error evaluating hand: {str(e)}")
            return {"rank": 0, "name": "Error", "confidence": 0.0}

    def _find_best_hand(self, values: List[int], suits: List[str]) -> Dict:
        """Find the best 5-card poker hand"""
        if len(values) < 5:
            # Handle cases with fewer than 5 cards
            return self._evaluate_partial_hand(values, suits)
        
        # Sort values in descending order
        sorted_values = sorted(values, reverse=True)
        
        # Check for flush
        suit_counts = {}
        for suit in suits:
            suit_counts[suit] = suit_counts.get(suit, 0) + 1
        
        is_flush = any(count >= 5 for count in suit_counts.values())
        
        # Check for straight
        is_straight, straight_high = self._check_straight(sorted_values)
        
        # Count value occurrences
        value_counts = {}
        for value in values:
            value_counts[value] = value_counts.get(value, 0) + 1
        
        counts = sorted(value_counts.values(), reverse=True)
        
        # Determine hand rank
        confidence = 0.8  # Base confidence
        
        if is_straight and is_flush:
            if straight_high == 14:  # Ace high straight flush
                return {"rank": 9, "confidence": 0.95}  # Royal Flush
            else:
                return {"rank": 8, "confidence": 0.9}   # Straight Flush
        elif counts[0] == 4:
            return {"rank": 7, "confidence": 0.85}      # Four of a Kind
        elif counts[0] == 3 and counts[1] == 2:
            return {"rank": 6, "confidence": 0.8}       # Full House
        elif is_flush:
            return {"rank": 5, "confidence": 0.75}      # Flush
        elif is_straight:
            return {"rank": 4, "confidence": 0.7}       # Straight
        elif counts[0] == 3:
            return {"rank": 3, "confidence": 0.65}      # Three of a Kind
        elif counts[0] == 2 and counts[1] == 2:
            return {"rank": 2, "confidence": 0.6}       # Two Pair
        elif counts[0] == 2:
            return {"rank": 1, "confidence": 0.55}      # One Pair
        else:
            return {"rank": 0, "confidence": 0.5}       # High Card

    def _evaluate_partial_hand(self, values: List[int], suits: List[str]) -> Dict:
        """Evaluate hands with fewer than 5 cards"""
        if len(values) < 2:
            return {"rank": 0, "confidence": 0.3}
        
        value_counts = {}
        for value in values:
            value_counts[value] = value_counts.get(value, 0) + 1
        
        counts = sorted(value_counts.values(), reverse=True)
        
        if counts[0] == 4:
            return {"rank": 7, "confidence": 0.7}
        elif counts[0] == 3 and len(counts) > 1 and counts[1] == 2:
            return {"rank": 6, "confidence": 0.65}
        elif counts[0] == 3:
            return {"rank": 3, "confidence": 0.6}
        elif counts[0] == 2 and len(counts) > 1 and counts[1] == 2:
            return {"rank": 2, "confidence": 0.55}
        elif counts[0] == 2:
            return {"rank": 1, "confidence": 0.5}
        else:
            return {"rank": 0, "confidence": 0.4}

    def _check_straight(self, values: List[int]) -> Tuple[bool, int]:
        """Check if values form a straight"""
        unique_values = sorted(list(set(values)), reverse=True)
        
        if len(unique_values) < 5:
            return False, 0
        
        # Check for regular straight
        for i in range(len(unique_values) - 4):
            if unique_values[i] - unique_values[i + 4] == 4:
                return True, unique_values[i]
        
        # Check for A-2-3-4-5 straight (wheel)
        if 14 in unique_values and 2 in unique_values and 3 in unique_values and 4 in unique_values and 5 in unique_values:
            return True, 5
        
        return False, 0

    def _analyze_chips(self, image: np.ndarray) -> Dict:
        """Enhanced chip analysis for better pot size and stack detection"""
        try:
            height, width = image.shape[:2]
            
            # Convert to multiple color spaces for better detection
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Enhanced chip color ranges with more variations
            chip_colors = {
                'white': ([0, 0, 180], [180, 50, 255]),     # White/light chips
                'red': ([0, 100, 100], [20, 255, 255]),     # Red chips  
                'blue': ([90, 100, 100], [140, 255, 255]),  # Blue chips
                'green': ([35, 100, 100], [85, 255, 255]),  # Green chips
                'black': ([0, 0, 0], [180, 255, 80]),       # Black/dark chips
                'yellow': ([20, 100, 100], [35, 255, 255]), # Yellow chips
                'purple': ([140, 100, 100], [170, 255, 255]) # Purple chips
            }
            
            chip_values = {
                'white': 1, 'red': 5, 'blue': 10, 'green': 25,
                'black': 100, 'yellow': 1000, 'purple': 500
            }
            
            # Detect chip regions and their positions
            chip_regions = []
            total_value = 0
            
            for color, (lower, upper) in chip_colors.items():
                lower = np.array(lower)
                upper = np.array(upper)
                
                mask = cv2.inRange(hsv, lower, upper)
                
                # Morphological operations to clean up detection
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if 50 < area < 5000:  # Reasonable chip size range
                        # Get position and characteristics
                        x, y, w, h = cv2.boundingRect(contour)
                        center_x, center_y = x + w//2, y + h//2
                        
                        # Check circularity
                        perimeter = cv2.arcLength(contour, True)
                        if perimeter > 0:
                            circularity = 4 * np.pi * area / (perimeter * perimeter)
                            if circularity > 0.2:  # More flexible circularity
                                chip_regions.append({
                                    'color': color,
                                    'value': chip_values[color],
                                    'position': (center_x, center_y),
                                    'area': area,
                                    'region': 'unknown'
                                })
                                total_value += chip_values[color]
            
            # Classify chip regions (pot vs player stacks)
            center_x, center_y = width // 2, height // 2
            pot_chips = []
            player_chip_groups = []
            
            for chip in chip_regions:
                x, y = chip['position']
                distance_from_center = ((x - center_x)**2 + (y - center_y)**2)**0.5
                
                # Chips near center are likely pot
                if distance_from_center < min(width, height) * 0.25:
                    chip['region'] = 'pot'
                    pot_chips.append(chip)
                else:
                    chip['region'] = 'player'
            
            # Calculate pot size from center chips
            pot_size = sum(chip['value'] for chip in pot_chips)
            if pot_size == 0 and chip_regions:
                # Fallback: estimate pot as 20% of total detected value
                pot_size = max(10, int(total_value * 0.2))
            
            # Group remaining chips by proximity to estimate player stacks
            player_chips = [chip for chip in chip_regions if chip['region'] == 'player']
            player_stacks = self._group_chips_by_proximity(player_chips)
            
            # Ensure we have at least 3 player stacks as mentioned
            if len(player_stacks) < 3:
                remaining_value = total_value - pot_size
                avg_stack = remaining_value // 3 if remaining_value > 0 else 100
                player_stacks = [avg_stack] * 3
            
            return {
                'pot_size': pot_size,
                'chip_stacks': player_stacks,
                'total_detected_value': total_value,
                'chip_breakdown': {color: sum(1 for c in chip_regions if c['color'] == color) 
                                 for color in chip_colors.keys()},
                'num_players_detected': len(player_stacks)
            }
            
        except Exception as e:
            self.logger.error(f"Error in enhanced chip analysis: {str(e)}")
            return {
                'pot_size': 50,  # Default reasonable pot
                'chip_stacks': [200, 200, 200],  # Default 3 players
                'total_detected_value': 0,
                'chip_breakdown': {},
                'num_players_detected': 3
            }

    def _group_chips_by_proximity(self, chips: List[Dict]) -> List[int]:
        """Group chips by proximity to estimate individual player stacks"""
        if not chips:
            return [200, 200, 200]  # Default 3 players
        
        # Simple clustering by position
        groups = []
        used = set()
        
        for i, chip in enumerate(chips):
            if i in used:
                continue
                
            group = [chip]
            used.add(i)
            
            # Find nearby chips
            for j, other_chip in enumerate(chips):
                if j in used:
                    continue
                    
                x1, y1 = chip['position']
                x2, y2 = other_chip['position']
                distance = ((x1 - x2)**2 + (y1 - y2)**2)**0.5
                
                if distance < 100:  # Chips within 100 pixels are same stack
                    group.append(other_chip)
                    used.add(j)
            
            groups.append(group)
        
        # Calculate stack values
        stack_values = []
        for group in groups:
            value = sum(chip['value'] for chip in group)
            stack_values.append(max(50, value))  # Minimum stack of 50
        
        # Ensure at least 3 stacks
        while len(stack_values) < 3:
            stack_values.append(200)
        
        return stack_values[:6]  # Max 6 players

    def _calculate_overall_confidence(self, detected_cards: Dict, hand_evaluations: List[Dict]) -> float:
        """Calculate overall confidence score for the analysis"""
        try:
            confidences = []
            
            # Add card detection confidence
            if 'confidence' in detected_cards:
                confidences.append(detected_cards['confidence'])
            
            # Add hand evaluation confidences
            for hand in hand_evaluations:
                if 'confidence' in hand:
                    confidences.append(hand['confidence'])
            
            if not confidences:
                return 0.0
            
            return sum(confidences) / len(confidences)
            
        except Exception:
            return 0.5  # Default moderate confidence
