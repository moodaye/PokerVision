import cv2
import numpy as np
from typing import List, Dict

class CardTemplates:
    """Class to manage card templates for recognition"""
    
    def __init__(self):
        self.templates = self._generate_basic_templates()
    
    def _generate_basic_templates(self) -> List[Dict]:
        """Generate basic card templates using simple shapes and text"""
        templates = []
        
        # Card values and suits
        values = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']
        suits = ['hearts', 'diamonds', 'clubs', 'spades']
        
        # Generate simple templates for each card
        for suit in suits:
            for value in values:
                template = self._create_card_template(value, suit)
                templates.append({
                    'value': value,
                    'suit': suit,
                    'template': template
                })
        
        return templates
    
    def _create_card_template(self, value: str, suit: str) -> np.ndarray:
        """Create a simple card template with value and suit symbols"""
        # Create a blank white template
        template = np.ones((150, 100), dtype=np.uint8) * 255
        
        # Add border
        cv2.rectangle(template, (2, 2), (97, 147), 0, 2)
        
        # Add value text in top-left corner
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8 if len(value) == 1 else 0.6
        thickness = 2
        
        # Position for value
        text_size = cv2.getTextSize(value, font, font_scale, thickness)[0]
        text_x = 8
        text_y = 20
        
        cv2.putText(template, value, (text_x, text_y), font, font_scale, (0, 0, 0), thickness)
        
        # Add suit symbol
        suit_symbol = self._get_suit_symbol(suit)
        suit_y = text_y + 15
        cv2.putText(template, suit_symbol, (text_x, suit_y), font, 0.5, (0, 0, 0), 1)
        
        # Add larger suit symbol in center
        center_x = 50
        center_y = 75
        cv2.putText(template, suit_symbol, (center_x - 10, center_y), font, 1.5, (0, 0, 0), 2)
        
        # For face cards, add some distinguishing features
        if value in ['J', 'Q', 'K']:
            # Add some decorative elements
            cv2.circle(template, (center_x, center_y - 20), 8, (0, 0, 0), 1)
            cv2.circle(template, (center_x, center_y + 20), 8, (0, 0, 0), 1)
        
        return template
    
    def _get_suit_symbol(self, suit: str) -> str:
        """Get text symbol for suit"""
        suit_symbols = {
            'hearts': '♥',
            'diamonds': '♦',
            'clubs': '♣',
            'spades': '♠'
        }
        return suit_symbols.get(suit, '?')
    
    def get_all_templates(self) -> List[Dict]:
        """Get all card templates"""
        return self.templates
    
    def get_template(self, value: str, suit: str) -> np.ndarray:
        """Get template for specific card"""
        for template_info in self.templates:
            if template_info['value'] == value and template_info['suit'] == suit:
                return template_info['template']
        return np.array([])
    
    def add_custom_template(self, value: str, suit: str, template: np.ndarray):
        """Add a custom template"""
        self.templates.append({
            'value': value,
            'suit': suit,
            'template': template
        })
