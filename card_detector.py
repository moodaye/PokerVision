import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
import os

class CardDetector:
    """Class for detecting and recognizing playing cards in images"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Load card templates
        from static.card_templates import CardTemplates
        self.templates = CardTemplates()
        
        # Detection parameters
        self.card_min_area = 1000
        self.card_max_area = 50000
        self.template_threshold = 0.6

    def detect_cards(self, image: np.ndarray) -> Dict:
        """Detect and recognize cards in the image"""
        try:
            # Preprocess image
            processed_image = self._preprocess_image(image)
            
            # Find card contours
            card_contours = self._find_card_contours(processed_image)
            
            if not card_contours:
                return {
                    'player_cards': [],
                    'community_cards': [],
                    'confidence': 0.0,
                    'error': 'No cards detected'
                }
            
            # Extract and recognize individual cards
            detected_cards = []
            total_confidence = 0.0
            
            for contour in card_contours:
                card_info = self._extract_and_recognize_card(image, contour)
                if card_info:
                    detected_cards.append(card_info)
                    total_confidence += card_info['confidence']
            
            if not detected_cards:
                return {
                    'player_cards': [],
                    'community_cards': [],
                    'confidence': 0.0,
                    'error': 'No cards recognized'
                }
            
            # Classify cards as player cards vs community cards
            classified_cards = self._classify_cards(detected_cards, image.shape)
            
            avg_confidence = total_confidence / len(detected_cards)
            
            return {
                'player_cards': classified_cards['player_cards'],
                'community_cards': classified_cards['community_cards'],
                'confidence': avg_confidence,
                'total_cards_detected': len(detected_cards)
            }
            
        except Exception as e:
            self.logger.error(f"Error detecting cards: {str(e)}")
            return {
                'player_cards': [],
                'community_cards': [],
                'confidence': 0.0,
                'error': f'Detection failed: {str(e)}'
            }

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for better card detection"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        return thresh

    def _find_card_contours(self, processed_image: np.ndarray) -> List:
        """Find contours that likely represent cards"""
        # Find contours
        contours, _ = cv2.findContours(
            processed_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        card_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area
            if self.card_min_area < area < self.card_max_area:
                # Check aspect ratio (cards are roughly rectangular)
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h
                
                # Playing cards have aspect ratio around 0.7 (width/height)
                if 0.5 < aspect_ratio < 1.5:
                    # Check if contour has 4 corners (rectangular)
                    epsilon = 0.02 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    
                    if len(approx) >= 4:
                        card_contours.append(contour)
        
        return card_contours

    def _extract_and_recognize_card(self, image: np.ndarray, contour) -> Optional[Dict]:
        """Extract card region and recognize the card"""
        try:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Extract card region with some padding
            padding = 5
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            card_region = image[y1:y2, x1:x2]
            
            if card_region.size == 0:
                return None
            
            # Recognize the card
            recognition_result = self._recognize_card_region(card_region)
            
            if recognition_result:
                return {
                    'value': recognition_result['value'],
                    'suit': recognition_result['suit'],
                    'confidence': recognition_result['confidence'],
                    'position': {'x': x + w//2, 'y': y + h//2, 'width': w, 'height': h}
                }
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error extracting card: {str(e)}")
            return None

    def _recognize_card_region(self, card_region: np.ndarray) -> Optional[Dict]:
        """Recognize a card from its extracted region"""
        try:
            # Resize card region to standard size for template matching
            standard_height = 200
            aspect_ratio = card_region.shape[1] / card_region.shape[0]
            standard_width = int(standard_height * aspect_ratio)
            
            resized_card = cv2.resize(card_region, (standard_width, standard_height))
            gray_card = cv2.cvtColor(resized_card, cv2.COLOR_BGR2GRAY) if len(resized_card.shape) == 3 else resized_card
            
            best_match = None
            best_confidence = 0.0
            
            # Try to match against all card templates
            for template_info in self.templates.get_all_templates():
                template = template_info['template']
                
                # Resize template to match card region
                template_resized = cv2.resize(template, (standard_width, standard_height))
                
                # Template matching
                result = cv2.matchTemplate(gray_card, template_resized, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(result)
                
                if max_val > best_confidence and max_val > self.template_threshold:
                    best_confidence = max_val
                    best_match = template_info
            
            if best_match:
                return {
                    'value': best_match['value'],
                    'suit': best_match['suit'],
                    'confidence': best_confidence
                }
            
            # If template matching fails, try basic corner recognition
            return self._recognize_card_corners(gray_card)
            
        except Exception as e:
            self.logger.error(f"Error recognizing card: {str(e)}")
            return None

    def _recognize_card_corners(self, gray_card: np.ndarray) -> Optional[Dict]:
        """Fallback method to recognize cards by analyzing corners"""
        try:
            # Extract top-left corner (where rank and suit are typically located)
            h, w = gray_card.shape
            corner = gray_card[0:h//4, 0:w//4]
            
            # Apply thresholding to get clear symbols
            _, thresh_corner = cv2.threshold(corner, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # This is a simplified recognition - in a full implementation,
            # you would have more sophisticated pattern recognition
            
            # For now, return a basic recognition result with lower confidence
            return {
                'value': 'Unknown',
                'suit': 'Unknown',
                'confidence': 0.3
            }
            
        except Exception:
            return None

    def _classify_cards(self, detected_cards: List[Dict], image_shape: Tuple) -> Dict:
        """Classify detected cards as player cards or community cards based on position"""
        height, width = image_shape[:2]
        
        player_cards = []
        community_cards = []
        
        for card in detected_cards:
            pos = card['position']
            x, y = pos['x'], pos['y']
            
            # Classify based on position in image
            # Community cards are typically in the center
            center_x, center_y = width // 2, height // 2
            
            # Calculate distance from center
            dist_from_center = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
            
            # If card is close to center, consider it a community card
            center_threshold = min(width, height) * 0.3
            
            if dist_from_center < center_threshold:
                community_cards.append(card)
            else:
                player_cards.append(card)
        
        return {
            'player_cards': player_cards,
            'community_cards': community_cards
        }
