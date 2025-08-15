# Poker Game Analyzer

## Overview

This is a Flask-based web application that analyzes poker game images using computer vision techniques. The application detects playing cards in uploaded images, recognizes their values and suits, and provides analysis of poker hands and game states. It features a modern web interface with drag-and-drop image upload functionality and real-time analysis results.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Web Framework**: Bootstrap 5 with dark theme for responsive UI
- **Upload Interface**: Drag-and-drop file upload with visual feedback
- **Real-time Updates**: JavaScript-based form handling with loading states
- **Styling**: Custom CSS for poker-themed visual elements including card displays with suit-specific coloring

### Backend Architecture
- **Web Framework**: Flask with modular Blueprint structure for route organization
- **Image Processing**: OpenCV (cv2) for computer vision tasks
- **Card Detection**: Custom CardDetector class using contour detection and template matching
- **Game Analysis**: PokerAnalyzer class for evaluating poker hands and game states
- **File Handling**: Secure file upload with validation, size limits (16MB), and unique filename generation using UUID

### Core Components
- **Card Detection Pipeline**: Multi-stage process including image preprocessing, contour detection, and template-based card recognition
- **Template System**: CardTemplates class generates synthetic card templates for recognition using simple shapes and text rendering
- **Hand Evaluation**: Poker hand ranking system supporting standard poker hands from High Card to Royal Flush
- **Error Handling**: Comprehensive error handling with specific HTTP status codes and user-friendly error messages

### File Upload System
- **Security**: Filename sanitization using Werkzeug's secure_filename
- **Validation**: File type restrictions to image formats only
- **Storage**: Local file system storage in uploads directory with automatic directory creation
- **Processing**: Temporary file handling for image analysis

## External Dependencies

### Core Libraries
- **Flask**: Web application framework
- **OpenCV (cv2)**: Computer vision and image processing
- **NumPy**: Numerical computing for image array manipulation
- **Werkzeug**: WSGI utilities for secure file handling

### Frontend Libraries
- **Bootstrap 5**: CSS framework with agent dark theme from Replit CDN
- **Font Awesome 6**: Icon library for UI elements
- **Standard Web APIs**: File API for drag-and-drop functionality

### Development Tools
- **Python Logging**: Built-in logging for debugging and monitoring
- **UUID**: Unique identifier generation for file naming
- **OS Module**: File system operations and environment variable handling

### Deployment Configuration
- **ProxyFix Middleware**: Werkzeug middleware for handling proxy headers
- **Environment Variables**: SESSION_SECRET for Flask session management
- **WSGI Ready**: Configured for production deployment with proper host binding