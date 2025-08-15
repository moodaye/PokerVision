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
        
        # Detection parameters - more flexible for real poker images
        self.card_min_area = 500      # Smaller minimum area
        self.card_max_area = 100000   # Larger maximum area
        self.template_threshold = 0.4 # Lower threshold for better matching

    def detect_cards(self, image: np.ndarray) -> Dict:
        """Detect and recognize cards in the image"""
        try:
            # Preprocess image
            processed_image = self._preprocess_image(image)
            
            # Find card contours using multiple approaches
            edge_contours = self._find_card_contours(processed_image)
            
            # Also try color-based detection for poker screenshots
            color_regions = self._find_card_regions_by_color(image)
            
            # Combine both approaches
            all_contours = edge_contours + color_regions
            
            if not all_contours:
                return {
                    'player_cards': [],
                    'community_cards': [],
                    'confidence': 0.0,
                    'error': 'No cards detected'
                }
            
            # Extract and recognize individual cards
            detected_cards = []
            total_confidence = 0.0
            
            for contour in all_contours:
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
        
        # Apply multiple preprocessing techniques for robustness
        
        # 1. Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # 2. Try edge detection first
        edges = cv2.Canny(blurred, 50, 150)
        
        # 3. Morphological operations to close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        return closed

    def _find_card_contours(self, processed_image: np.ndarray) -> List:
        """Find contours that likely represent cards"""
        # Find contours
        contours, _ = cv2.findContours(
            processed_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        card_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area - more flexible
            if self.card_min_area < area < self.card_max_area:
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h
                
                # More flexible aspect ratio for different card orientations
                # Standard card ratio is about 0.64, but allow more flexibility
                if 0.4 < aspect_ratio < 2.0:
                    # Check if contour is reasonably rectangular
                    hull = cv2.convexHull(contour)
                    hull_area = cv2.contourArea(hull)
                    
                    if hull_area > 0:
                        solidity = area / hull_area
                        # Cards should be fairly solid (convex)
                        if solidity > 0.5:
                            card_contours.append(contour)
        
        # Sort by area (largest first) to prioritize bigger cards
        card_contours.sort(key=cv2.contourArea, reverse=True)
        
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
        """Enhanced fallback method to recognize cards by analyzing corners"""
        try:
            h, w = gray_card.shape
            
            # Try multiple corner positions for robustness
            corners = [
                gray_card[0:h//3, 0:w//3],       # Top-left
                gray_card[2*h//3:h, 2*w//3:w],   # Bottom-right (upside down)
            ]
            
            best_result = None
            best_confidence = 0.0
            
            for corner in corners:
                if corner.size == 0:
                    continue
                    
                # Apply multiple thresholding techniques
                techniques = [
                    cv2.threshold(corner, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
                    cv2.adaptiveThreshold(corner, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2),
                    cv2.adaptiveThreshold(corner, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
                ]
                
                for thresh_corner in techniques:
                    # Basic pattern analysis for common card elements
                    result = self._analyze_corner_patterns(thresh_corner)
                    if result and result['confidence'] > best_confidence:
                        best_confidence = result['confidence']
                        best_result = result
            
            return best_result if best_result else {
                'value': 'Unknown',
                'suit': 'Unknown', 
                'confidence': 0.2
            }
            
        except Exception:
            return {
                'value': 'Unknown',
                'suit': 'Unknown',
                'confidence': 0.1
            }

    def _analyze_corner_patterns(self, thresh_corner: np.ndarray) -> Optional[Dict]:
        """Analyze corner patterns to identify card value and suit"""
        try:
            # Look for text-like regions (card values)
            contours, _ = cv2.findContours(thresh_corner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return None
                
            # Count significant contours (letters/numbers)
            significant_contours = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if 50 < area < 2000:  # Filter reasonable sizes for card symbols
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    if 0.2 < aspect_ratio < 3.0:  # Reasonable aspect ratios for text
                        significant_contours.append(contour)
            
            # Basic heuristics based on contour count and characteristics
            num_contours = len(significant_contours)
            
            # Simple pattern recognition
            if num_contours >= 2:  # Likely has both rank and suit
                return {
                    'value': 'Detected',
                    'suit': 'Detected', 
                    'confidence': 0.6
                }
            elif num_contours == 1:  # Might be A or other single symbol
                return {
                    'value': 'Partial',
                    'suit': 'Unknown',
                    'confidence': 0.4
                }
            else:
                return None
                
        except Exception:
            return None

    def _classify_cards(self, detected_cards: List[Dict], image_shape: Tuple) -> Dict:
        """Enhanced card classification for better multi-player detection"""
        height, width = image_shape[:2]
        
        player_cards = []
        community_cards = []
        
        if not detected_cards:
            return {'player_cards': [], 'community_cards': []}
        
        # Sort cards by position for better analysis
        sorted_cards = sorted(detected_cards, key=lambda card: card['position']['y'])
        
        # Analyze card positions to better distinguish community vs player cards
        center_x, center_y = width // 2, height // 2
        
        # Calculate position statistics
        y_positions = [card['position']['y'] for card in detected_cards]
        avg_y = sum(y_positions) / len(y_positions)
        
        for card in detected_cards:
            pos = card['position']
            x, y = pos['x'], pos['y']
            
            # Enhanced classification logic
            dist_from_center = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
            
            # Community cards are usually:
            # 1. Near horizontal center
            # 2. In a row (similar Y coordinates)
            # 3. In the middle area of the screen
            
            horizontal_center_dist = abs(x - center_x)
            vertical_center_dist = abs(y - center_y)
            
            # More nuanced classification
            is_horizontally_centered = horizontal_center_dist < width * 0.4
            is_vertically_centered = vertical_center_dist < height * 0.3
            is_near_avg_y = abs(y - avg_y) < 50  # Cards in same row
            
            # Community card criteria (more flexible)
            if (is_horizontally_centered and is_vertically_centered) or \
               (is_horizontally_centered and is_near_avg_y and len(detected_cards) > 2):
                community_cards.append(card)
            else:
                player_cards.append(card)
        
        # Post-process: if too many community cards, reclassify some as player cards
        if len(community_cards) > 5:  # Max 5 community cards in poker
            # Keep the most centered ones as community cards
            community_cards.sort(key=lambda card: 
                abs(card['position']['x'] - center_x) + abs(card['position']['y'] - center_y))
            excess_cards = community_cards[5:]
            community_cards = community_cards[:5]
            player_cards.extend(excess_cards)
        
        # If no community cards detected but we have many cards, 
        # assume some central ones are community cards
        if len(community_cards) == 0 and len(detected_cards) > 4:
            # Take cards closest to center as potential community cards
            cards_by_center_dist = sorted(detected_cards, key=lambda card:
                abs(card['position']['x'] - center_x) + abs(card['position']['y'] - center_y))
            
            # Take up to 3 most central cards as community cards
            potential_community = cards_by_center_dist[:min(3, len(detected_cards)//2)]
            community_cards.extend(potential_community)
            player_cards = [card for card in detected_cards if card not in potential_community]
        
        # Special handling for user's cards (often at bottom of screen)
        user_cards = []
        other_player_cards = []
        
        for card in player_cards:
            y = card['position']['y']
            # Cards in bottom 25% of screen are likely user's cards
            if y > height * 0.75:
                user_cards.append(card)
            else:
                other_player_cards.append(card)
        
        # Combine user cards and other player cards, prioritizing user cards
        final_player_cards = user_cards + other_player_cards
        
        return {
            'player_cards': final_player_cards,
            'community_cards': community_cards,
            'user_cards': user_cards,  # Specifically user's cards
            'num_players_estimated': max(1, len(final_player_cards) // 2)
        }

    def _find_card_regions_by_color(self, image: np.ndarray) -> List:
        """Find card regions using color-based detection for poker screenshots"""
        try:
            # Convert to HSV for better color detection
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # Define color ranges for typical card backgrounds (white/light colors)
            lower_white = np.array([0, 0, 180])
            upper_white = np.array([180, 30, 255])
            
            # Create mask for white/light regions
            mask = cv2.inRange(hsv, lower_white, upper_white)
            
            # Morphological operations to clean up the mask
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # Find contours in the mask
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            card_contours = []
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if self.card_min_area < area < self.card_max_area:
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = float(w) / h
                    
                    # Look for rectangular card-like shapes
                    if 0.4 < aspect_ratio < 2.0:
                        card_contours.append(contour)
            
            return card_contours
            
        except Exception as e:
            self.logger.error(f"Error in color-based detection: {str(e)}")
            return []
