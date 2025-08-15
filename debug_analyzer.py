#!/usr/bin/env python3
"""
Debug utility for poker analyzer to help understand what's being detected
"""

import sys
import cv2
import numpy as np
from poker_analyzer import PokerAnalyzer
from card_detector import CardDetector
import json


def debug_image_analysis(image_path: str):
    """Debug the analysis of a poker image with detailed output"""
    print(f"\n🔍 Debug Analysis for: {image_path}")
    print("=" * 60)
    
    try:
        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Error: Could not load image from {image_path}")
            return
            
        print(f"📊 Image Info: {image.shape[1]}x{image.shape[0]} pixels")
        
        # Test card detection directly
        print("\n🎯 Card Detection Analysis:")
        detector = CardDetector()
        detected_cards = detector.detect_cards(image)
        
        print(f"Total cards found: {detected_cards.get('total_cards_detected', 0)}")
        print(f"Player cards: {len(detected_cards.get('player_cards', []))}")
        print(f"Community cards: {len(detected_cards.get('community_cards', []))}")
        print(f"Detection confidence: {detected_cards.get('confidence', 0):.2f}")
        
        if 'error' in detected_cards:
            print(f"⚠️  Detection Error: {detected_cards['error']}")
        
        # Show card details
        if detected_cards.get('player_cards'):
            print("\n👤 Player Cards Details:")
            for i, card in enumerate(detected_cards['player_cards']):
                pos = card.get('position', {})
                print(f"  Card {i+1}: {card.get('value', 'Unknown')} of {card.get('suit', 'Unknown')}")
                print(f"    Position: ({pos.get('x', 0)}, {pos.get('y', 0)}) Size: {pos.get('width', 0)}x{pos.get('height', 0)}")
                print(f"    Confidence: {card.get('confidence', 0):.2f}")
        
        if detected_cards.get('community_cards'):
            print("\n🏘️  Community Cards Details:")
            for i, card in enumerate(detected_cards['community_cards']):
                pos = card.get('position', {})
                print(f"  Card {i+1}: {card.get('value', 'Unknown')} of {card.get('suit', 'Unknown')}")
                print(f"    Position: ({pos.get('x', 0)}, {pos.get('y', 0)}) Size: {pos.get('width', 0)}x{pos.get('height', 0)}")
                print(f"    Confidence: {card.get('confidence', 0):.2f}")
        
        # Full poker analysis
        print("\n🃏 Full Poker Analysis:")
        analyzer = PokerAnalyzer()
        result = analyzer.analyze_poker_image(image_path)
        
        print(f"Success: {result.get('success', False)}")
        print(f"Game State: {result.get('game_state', 'Unknown')}")
        print(f"Pot Size: ${result.get('pot_size', 0)}")
        print(f"Chip Stacks: {result.get('chip_stacks', [])}")
        print(f"Overall Confidence: {result.get('confidence', 0):.2f}")
        
        if result.get('player_hands'):
            print(f"\n🎰 Hand Evaluations:")
            for hand in result['player_hands']:
                print(f"  Player {hand.get('player', '?')}: {hand.get('hand_name', 'Unknown')} (confidence: {hand.get('confidence', 0):.2f})")
        
        # Save debug visualization if possible
        debug_image = create_debug_visualization(image, detected_cards)
        if debug_image is not None:
            debug_filename = f"debug_{image_path.split('/')[-1]}"
            cv2.imwrite(debug_filename, debug_image)
            print(f"\n💾 Debug visualization saved as: {debug_filename}")
        
        return result
        
    except Exception as e:
        print(f"❌ Debug analysis failed: {str(e)}")
        return None


def create_debug_visualization(image: np.ndarray, detected_cards: dict) -> np.ndarray:
    """Create a debug visualization showing detected card regions"""
    try:
        debug_img = image.copy()
        
        # Draw player cards in blue
        for i, card in enumerate(detected_cards.get('player_cards', [])):
            pos = card.get('position', {})
            x, y = pos.get('x', 0), pos.get('y', 0)
            w, h = pos.get('width', 0), pos.get('height', 0)
            
            # Draw rectangle
            cv2.rectangle(debug_img, (x - w//2, y - h//2), (x + w//2, y + h//2), (255, 0, 0), 3)
            # Add label
            cv2.putText(debug_img, f"P{i+1}", (x - 10, y - h//2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Draw community cards in green
        for i, card in enumerate(detected_cards.get('community_cards', [])):
            pos = card.get('position', {})
            x, y = pos.get('x', 0), pos.get('y', 0)
            w, h = pos.get('width', 0), pos.get('height', 0)
            
            # Draw rectangle
            cv2.rectangle(debug_img, (x - w//2, y - h//2), (x + w//2, y + h//2), (0, 255, 0), 3)
            # Add label
            cv2.putText(debug_img, f"C{i+1}", (x - 10, y - h//2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return debug_img
        
    except Exception as e:
        print(f"⚠️  Could not create debug visualization: {str(e)}")
        return None


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python debug_analyzer.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    result = debug_image_analysis(image_path)
    
    if result:
        print(f"\n📋 Raw JSON Result:")
        print(json.dumps(result, indent=2))