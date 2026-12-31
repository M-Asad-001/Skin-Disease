# app.py
from flask import Flask
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dermascan_secret_key_2024')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
IS_VERCEL = bool(os.environ.get('VERCEL'))
app.config['UPLOAD_FOLDER'] = '/tmp/uploads' if IS_VERCEL else 'static/uploads'
app.config['REPORTS_FOLDER'] = '/tmp/reports' if IS_VERCEL else 'static/reports'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'webp'}

# Create directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORTS_FOLDER'], exist_ok=True)

# Initialize database (disable double init warning)
from database import init_db
init_db()

# Load model
from model_loader import load_model
load_model()

# Register routes
from auth_routes import auth_bp
from prediction_routes import prediction_bp
from page_routes import page_bp

app.register_blueprint(auth_bp)
app.register_blueprint(prediction_bp)
app.register_blueprint(page_bp)

# Add this import at the top
from chatbot import chatbot_bp

# Add this after registering other blueprints
app.register_blueprint(chatbot_bp)

# Health check for Hugging Face
@app.route('/health')
def health():
    from model_loader import get_model
    model = get_model()
    return {
        'status': 'healthy' if model is not None else 'loading',
        'model_loaded': model is not None
    }

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    app.run(host='0.0.0.0', port=port)