#!/usr/bin/env python3
"""
Training system for poker analyzer to learn from user corrections
"""

import json
import os
import cv2
import numpy as np
from typing import Dict, List, Any
from datetime import datetime
import logging

class PokerTrainingSystem:
    def __init__(self):
        self.training_data_file = "training_data.json"
        self.training_data = self._load_training_data()
        self.logger = logging.getLogger(__name__)
        
    def _load_training_data(self) -> Dict:
        """Load existing training data"""
        if os.path.exists(self.training_data_file):
            try:
                with open(self.training_data_file, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "training_samples": [],
            "learned_patterns": {
                "card_regions": [],
                "chip_regions": [],
                "pot_regions": [],
                "player_positions": []
            },
            "detection_parameters": {
                "card_min_area": 500,
                "card_max_area": 100000,
                "chip_min_area": 50,
                "chip_max_area": 5000
            }
        }
    
    def _save_training_data(self):
        """Save training data to file"""
        try:
            with open(self.training_data_file, 'w') as f:
                json.dump(self.training_data, f, indent=2)
        except Exception as e:
            self.logger.error(f"Failed to save training data: {str(e)}")
    
    def add_training_sample(self, image_path: str, correct_analysis: Dict):
        """Add a training sample with correct analysis"""
        try:
            # Load and analyze the image
            image = cv2.imread(image_path)
            if image is None:
                return False
                
            training_sample = {
                "timestamp": datetime.now().isoformat(),
                "image_filename": os.path.basename(image_path),
                "image_dimensions": image.shape[:2],
                "correct_analysis": correct_analysis,
                "extracted_features": self._extract_image_features(image)
            }
            
            self.training_data["training_samples"].append(training_sample)
            self._update_learned_patterns(training_sample)
            self._save_training_data()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add training sample: {str(e)}")
            return False

    def add_training_sample_without_image(self, correct_analysis: Dict):
        """Add a training sample without requiring an actual image file"""
        try:
            training_sample = {
                "timestamp": datetime.now().isoformat(),
                "image_filename": "user_correction",
                "image_dimensions": [600, 800],  # Default dimensions
                "correct_analysis": correct_analysis,
                "extracted_features": {
                    "rectangular_regions": [],
                    "circular_regions": [],
                    "color_regions": {},
                    "image_stats": {
                        "mean_brightness": 128,
                        "contrast": 50,
                        "dominant_colors": []
                    }
                }
            }
            
            self.training_data["training_samples"].append(training_sample)
            self._update_learned_patterns(training_sample)
            self._save_training_data()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add training sample without image: {str(e)}")
            return False
    
    def _extract_image_features(self, image: np.ndarray) -> Dict:
        """Extract features from the image for learning"""
        height, width = image.shape[:2]
        
        # Convert to different color spaces
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Find all rectangular regions (potential cards/chips)
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        rectangular_regions = []
        circular_regions = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                
                # Categorize by shape
                if 0.3 < aspect_ratio < 2.0:  # Potentially rectangular
                    rectangular_regions.append({
                        "position": [x + w//2, y + h//2],
                        "size": [w, h],
                        "area": area,
                        "aspect_ratio": aspect_ratio,
                        "relative_position": [x/width, y/height]
                    })
                else:  # Potentially circular (chips)
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        if circularity > 0.3:
                            circular_regions.append({
                                "position": [x + w//2, y + h//2],
                                "area": area,
                                "circularity": circularity,
                                "relative_position": [x/width, y/height]
                            })
        
        # Color analysis
        color_regions = self._analyze_color_regions(hsv)
        
        return {
            "rectangular_regions": rectangular_regions,
            "circular_regions": circular_regions,
            "color_regions": color_regions,
            "image_stats": {
                "mean_brightness": np.mean(gray),
                "contrast": np.std(gray),
                "dominant_colors": self._get_dominant_colors(image)
            }
        }
    
    def _analyze_color_regions(self, hsv: np.ndarray) -> Dict:
        """Analyze color regions in the image"""
        color_ranges = {
            "white": ([0, 0, 200], [180, 30, 255]),
            "red": ([0, 100, 100], [20, 255, 255]),
            "blue": ([90, 100, 100], [140, 255, 255]),
            "green": ([35, 100, 100], [85, 255, 255]),
            "black": ([0, 0, 0], [180, 255, 50])
        }
        
        color_regions = {}
        for color_name, (lower, upper) in color_ranges.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            pixel_count = np.sum(mask > 0)
            color_regions[color_name] = pixel_count
            
        return color_regions
    
    def _get_dominant_colors(self, image: np.ndarray, k: int = 3) -> List:
        """Get dominant colors in the image"""
        try:
            # Reshape image to be a list of pixels
            pixels = image.reshape((-1, 3))
            pixels = np.float32(pixels)
            
            # Apply K-means clustering
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            
            # Convert back to uint8 and return
            centers = np.uint8(centers)
            return centers.tolist()
            
        except Exception:
            return []
    
    def _update_learned_patterns(self, sample: Dict):
        """Update learned patterns based on training sample"""
        correct_analysis = sample["correct_analysis"]
        features = sample["extracted_features"]
        
        # Learn card positions if provided
        if "user_cards" in correct_analysis:
            user_cards = correct_analysis["user_cards"]
            if user_cards:
                for card in user_cards:
                    if "position" in card:
                        self.training_data["learned_patterns"]["card_regions"].append({
                            "type": "user_card",
                            "relative_position": [
                                card["position"]["x"] / sample["image_dimensions"][1],
                                card["position"]["y"] / sample["image_dimensions"][0]
                            ]
                        })
        
        # Learn pot size patterns
        if "pot_size" in correct_analysis and correct_analysis["pot_size"] > 0:
            pot_indicators = {
                "actual_pot": correct_analysis["pot_size"],
                "image_features": features["image_stats"]
            }
            self.training_data["learned_patterns"]["pot_regions"].append(pot_indicators)
        
        # Learn player count patterns
        if "num_players" in correct_analysis:
            player_pattern = {
                "num_players": correct_analysis["num_players"],
                "rectangular_regions_count": len(features["rectangular_regions"]),
                "regions_in_zones": self._categorize_regions_by_zones(
                    features["rectangular_regions"], 
                    sample["image_dimensions"]
                )
            }
            self.training_data["learned_patterns"]["player_positions"].append(player_pattern)
    
    def _categorize_regions_by_zones(self, regions: List[Dict], image_dims: tuple) -> Dict:
        """Categorize regions by screen zones"""
        height, width = image_dims
        zones = {"top": 0, "center": 0, "bottom": 0, "left": 0, "right": 0}
        
        for region in regions:
            x, y = region["position"]
            
            # Vertical zones
            if y < height * 0.33:
                zones["top"] += 1
            elif y < height * 0.66:
                zones["center"] += 1
            else:
                zones["bottom"] += 1
            
            # Horizontal zones
            if x < width * 0.4:
                zones["left"] += 1
            elif x > width * 0.6:
                zones["right"] += 1
        
        return zones
    
    def get_learned_parameters(self) -> Dict:
        """Get optimized parameters based on training"""
        learned_params = self.training_data["detection_parameters"].copy()
        
        # Analyze training samples to optimize parameters
        if self.training_data["training_samples"]:
            # Adjust card detection parameters based on successful detections
            card_areas = []
            for sample in self.training_data["training_samples"]:
                for region in sample["extracted_features"]["rectangular_regions"]:
                    card_areas.append(region["area"])
            
            if card_areas:
                learned_params["card_min_area"] = max(100, int(np.percentile(card_areas, 10)))
                learned_params["card_max_area"] = min(200000, int(np.percentile(card_areas, 90)))
        
        return learned_params
    
    def predict_game_state(self, image_features: Dict) -> Dict:
        """Predict game state based on learned patterns"""
        if not self.training_data["training_samples"]:
            return {}
        
        # Simple pattern matching based on training data
        predictions = {}
        
        # Predict number of players based on rectangular regions
        num_regions = len(image_features["rectangular_regions"])
        player_predictions = []
        
        for pattern in self.training_data["learned_patterns"]["player_positions"]:
            if abs(pattern["rectangular_regions_count"] - num_regions) <= 2:
                player_predictions.append(pattern["num_players"])
        
        if player_predictions:
            predictions["estimated_players"] = int(np.mean(player_predictions))
        
        # Predict pot size based on image characteristics
        pot_predictions = []
        current_brightness = image_features["image_stats"]["mean_brightness"]
        
        for pattern in self.training_data["learned_patterns"]["pot_regions"]:
            pattern_brightness = pattern["image_features"]["mean_brightness"]
            if abs(pattern_brightness - current_brightness) < 50:
                pot_predictions.append(pattern["actual_pot"])
        
        if pot_predictions:
            predictions["estimated_pot"] = int(np.mean(pot_predictions))
        
        return predictions

# Training interface for easy corrections
def create_training_interface():
    """Create a simple training interface"""
    return """
    <div class="card mt-4">
        <div class="card-header">
            <h5>Training System - Correct the Analysis</h5>
        </div>
        <div class="card-body">
            <p>Help improve the accuracy by providing correct information:</p>
            <form id="trainingForm">
                <div class="row">
                    <div class="col-md-3">
                        <label>Actual Pot Size ($):</label>
                        <input type="number" class="form-control" id="actualPot" min="0">
                    </div>
                    <div class="col-md-3">
                        <label>Number of Players:</label>
                        <input type="number" class="form-control" id="numPlayers" min="1" max="10" value="3">
                    </div>
                    <div class="col-md-3">
                        <label>Game State:</label>
                        <select class="form-control" id="gameState">
                            <option value="pre-flop">Pre-flop</option>
                            <option value="flop">Flop</option>
                            <option value="turn">Turn</option>
                            <option value="river">River</option>
                        </select>
                    </div>
                    <div class="col-md-3">
                        <label>Your Hand Cards:</label>
                        <input type="text" class="form-control" id="userHand" placeholder="e.g., AH KS">
                    </div>
                </div>
                <div class="row mt-3">
                    <div class="col">
                        <label>Chip Stacks (comma separated, $):</label>
                        <input type="text" class="form-control" id="chipStacks" placeholder="e.g., 200, 350, 150">
                    </div>
                </div>
                <button type="button" class="btn btn-success mt-3" onclick="submitTraining()">
                    Submit Training Data
                </button>
            </form>
        </div>
    </div>
    """