import os
import logging
from flask import Flask
from werkzeug.middleware.proxy_fix import ProxyFix

# Configure logging
logging.basicConfig(level=logging.DEBUG)

# Create the app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key-change-in-production")
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

# Configure upload settings
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Import and register routes
from routes.webhook import webhook_bp
from routes.training import training_bp
from flask import render_template

app.register_blueprint(webhook_bp)
app.register_blueprint(training_bp)

@app.route('/')
def index():
    return render_template('index.html')

@app.errorhandler(413)
def too_large(e):
    return {"error": "File too large. Maximum size is 16MB."}, 413

@app.errorhandler(400)
def bad_request(e):
    return {"error": "Bad request. Please check your input."}, 400

@app.errorhandler(500)
def internal_error(e):
    return {"error": "Internal server error. Please try again later."}, 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
