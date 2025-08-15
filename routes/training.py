from flask import Blueprint, request, jsonify
from training_system import PokerTrainingSystem
import logging

training_bp = Blueprint('training', __name__)
logger = logging.getLogger(__name__)

@training_bp.route('/training/submit', methods=['POST'])
def submit_training_data():
    """Submit training data to improve analysis"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No training data provided'
            }), 400
        
        # Log the received data for debugging
        logger.info(f"Received training data: {data}")
        
        # Expected fields: pot_size, num_players, game_state, user_hand, chip_stacks
        required_fields = ['pot_size', 'num_players', 'game_state']
        for field in required_fields:
            if field not in data or data[field] is None or data[field] == '':
                logger.error(f"Missing or empty field: {field}, received value: {data.get(field, 'NOT_PRESENT')}")
                return jsonify({
                    'success': False,
                    'error': f'Missing or empty required field: {field}. Received: {data.get(field, "NOT_PRESENT")}'
                }), 400
        
        # Initialize training system
        trainer = PokerTrainingSystem()
        
        # Format the training data
        training_data = {
            'pot_size': int(data['pot_size']),
            'num_players': int(data['num_players']),
            'game_state': data['game_state'],
            'chip_stacks': [int(x.strip()) for x in data.get('chip_stacks', '').split(',') if x.strip()],
            'user_hand': data.get('user_hand', '').strip()
        }
        
        # Store training data without requiring actual image file
        # We'll create a mock training sample for the learning system
        success = trainer.add_training_sample_without_image(training_data)
        
        if success:
            return jsonify({
                'success': True,
                'message': 'Training data added successfully',
                'samples_count': len(trainer.training_data['training_samples'])
            }), 200
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to add training data'
            }), 500
            
    except Exception as e:
        logger.error(f"Training submission error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/training/stats', methods=['GET'])
def get_training_stats():
    """Get training system statistics"""
    try:
        trainer = PokerTrainingSystem()
        
        stats = {
            'total_samples': len(trainer.training_data['training_samples']),
            'learned_parameters': trainer.get_learned_parameters(),
            'pattern_counts': {
                'card_regions': len(trainer.training_data['learned_patterns']['card_regions']),
                'pot_regions': len(trainer.training_data['learned_patterns']['pot_regions']),
                'player_positions': len(trainer.training_data['learned_patterns']['player_positions'])
            }
        }
        
        return jsonify({
            'success': True,
            'stats': stats
        }), 200
        
    except Exception as e:
        logger.error(f"Training stats error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500