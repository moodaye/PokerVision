import os
import json
import logging
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from poker_analyzer import PokerAnalyzer
import uuid

webhook_bp = Blueprint('webhook', __name__)
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@webhook_bp.route('/webhook/analyze', methods=['POST'])
def analyze_poker_image():
    """Webhook endpoint to analyze poker game images"""
    try:
        # Check if request has file
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No image file provided',
                'details': 'Request must include an image file with key "image"'
            }), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected',
                'details': 'Empty filename provided'
            }), 400
        
        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': 'Invalid file type',
                'details': f'Allowed extensions: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400
        
        # Generate unique filename
        filename = secure_filename(file.filename or 'upload.jpg')
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save uploaded file
        file.save(filepath)
        logger.info(f"Saved uploaded file: {filepath}")
        
        try:
            # Analyze the image
            analyzer = PokerAnalyzer()
            result = analyzer.analyze_poker_image(filepath)
            
            # Add metadata
            result['metadata'] = {
                'filename': filename,
                'processing_id': unique_filename.split('_')[0],
                'file_size': os.path.getsize(filepath)
            }
            
            logger.info(f"Analysis completed for {filename}")
            return jsonify(result), 200
            
        except Exception as analysis_error:
            logger.error(f"Analysis failed: {str(analysis_error)}")
            return jsonify({
                'success': False,
                'error': 'Analysis failed',
                'details': str(analysis_error)
            }), 500
        
        finally:
            # Clean up uploaded file
            try:
                if os.path.exists(filepath):
                    os.remove(filepath)
                    logger.info(f"Cleaned up file: {filepath}")
            except Exception as cleanup_error:
                logger.warning(f"Failed to cleanup file {filepath}: {str(cleanup_error)}")
    
    except Exception as e:
        logger.error(f"Webhook error: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Internal server error',
            'details': str(e)
        }), 500

@webhook_bp.route('/webhook/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'poker-analyzer-webhook',
        'version': '1.0.0'
    }), 200

@webhook_bp.route('/webhook/info', methods=['GET'])
def service_info():
    """Service information endpoint"""
    return jsonify({
        'service': 'Poker Game Analyzer',
        'description': 'Analyzes poker game images to detect cards, evaluate hands, and report game state',
        'endpoints': {
            '/webhook/analyze': {
                'method': 'POST',
                'description': 'Analyze poker game image',
                'parameters': {
                    'image': 'Image file (PNG, JPG, JPEG, GIF, BMP, WEBP)'
                }
            },
            '/webhook/health': {
                'method': 'GET',
                'description': 'Health check endpoint'
            },
            '/webhook/info': {
                'method': 'GET',
                'description': 'Service information'
            }
        },
        'supported_formats': list(ALLOWED_EXTENSIONS),
        'max_file_size': '16MB',
        'features': [
            'Card detection and recognition',
            'Poker hand evaluation',
            'Game state detection (pre-flop, flop, turn, river)',
            'Pot size and chip stack estimation',
            'Confidence scoring'
        ]
    }), 200
