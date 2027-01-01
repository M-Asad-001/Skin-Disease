# app.py
import os
os.environ.setdefault("GRADIO_SSR_MODE", "false")

from flask import Flask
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

# Initialize database
from database import init_db
init_db()

# Load model
from model_loader import load_model, predict_image
load_model()

# Register routes
from auth_routes import auth_bp
from prediction_routes import prediction_bp
from page_routes import page_bp
from chatbot import chatbot_bp

app.register_blueprint(auth_bp)
app.register_blueprint(prediction_bp)
app.register_blueprint(page_bp)
app.register_blueprint(chatbot_bp)


@app.route('/health')
def health():
    from model_loader import get_model
    model = get_model()
    return {
        'status': 'healthy' if model is not None else 'loading',
        'model_loaded': model is not None
    }


def _run_hf_space():
    """Serve the full Flask app via FastAPI + Gradio (ZeroGPU-compatible)."""
    import socket
    import gradio as gr
    import uvicorn
    from fastapi import FastAPI
    from a2wsgi import WSGIMiddleware

    try:
        import spaces
        gpu_decorator = spaces.GPU
    except Exception:
        gpu_decorator = lambda fn: fn

    @gpu_decorator
    def gradio_predict(img):
        if img is None:
            return {}
        res = predict_image(img)
        if 'top5_predictions' in res:
            return {p['label']: p['confidence'] / 100.0 for p in res['top5_predictions']}
        return {}

    demo = gr.Interface(
        fn=gradio_predict,
        inputs=gr.Image(type='pil'),
        outputs=gr.Label(num_top_classes=5),
        title='DermaScan AI',
    )

    fastapi_app = FastAPI()
    fastapi_app = gr.mount_gradio_app(fastapi_app, demo, path='/gradio')
    fastapi_app.mount('/', WSGIMiddleware(app))

    port = int(os.environ.get('GRADIO_SERVER_PORT', os.environ.get('PORT', 7860)))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(('127.0.0.1', port)) == 0:
            port = 7861
            logger.info(f"Port 7860 already in use by Space proxy, binding on {port}")

    uvicorn.run(fastapi_app, host='0.0.0.0', port=port)


if __name__ == '__main__':
    if os.environ.get('SPACE_ID') or os.environ.get('RUN_GRADIO_WRAPPER') == '1':
        _run_hf_space()
    else:
        port = int(os.environ.get('PORT', 7860))
        app.run(host='0.0.0.0', port=port)
