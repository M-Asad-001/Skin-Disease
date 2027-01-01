# app.py
import logging
import os
import sys
from flask import Flask

# Patch asyncio teardown noise on Linux/Gradio containers
_orig_unraisable = sys.unraisablehook


def _unraisable_hook(args):
    if args.exc_type is ValueError and "Invalid file descriptor" in str(args.exc_value):
        return
    _orig_unraisable(args)


sys.unraisablehook = _unraisable_hook

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
flask_app = Flask(__name__)
flask_app.secret_key = os.environ.get("SECRET_KEY", "dermascan_secret_key_2024")
flask_app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
IS_VERCEL = bool(os.environ.get("VERCEL"))
flask_app.config["UPLOAD_FOLDER"] = "/tmp/uploads" if IS_VERCEL else "static/uploads"
flask_app.config["REPORTS_FOLDER"] = "/tmp/reports" if IS_VERCEL else "static/reports"
flask_app.config["ALLOWED_EXTENSIONS"] = {"png", "jpg", "jpeg", "webp"}

# Create directories
os.makedirs(flask_app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(flask_app.config["REPORTS_FOLDER"], exist_ok=True)

# Initialize database
from database import init_db
init_db()

# Load model
from model_loader import load_model
load_model()

# Register routes
from auth_routes import auth_bp
from prediction_routes import prediction_bp
from page_routes import page_bp
from chatbot import chatbot_bp

flask_app.register_blueprint(auth_bp)
flask_app.register_blueprint(prediction_bp)
flask_app.register_blueprint(page_bp)
flask_app.register_blueprint(chatbot_bp)


@flask_app.route("/health")
def health():
    from model_loader import get_model
    model = get_model()
    return {
        "status": "healthy" if model is not None else "loading",
        "model_loaded": model is not None,
    }


@flask_app.route("/gradio_api/startup-events")
def gradio_startup_events():
    from flask import Response
    return Response("data: {}\n\n", status=200, mimetype="text/event-stream")


if os.environ.get("SPACE_ID"):
    import spaces
    from gradio import Server
    from a2wsgi import WSGIMiddleware

    @spaces.GPU
    def _zerogpu_keepalive():
        return "GPU ready"

    app = Server()

    @app.api(name="gpu_keepalive")
    def gpu_keepalive():
        return _zerogpu_keepalive()

    app.mount("/", WSGIMiddleware(flask_app))
    demo = app
else:
    app = flask_app


if __name__ == "__main__":
    if os.environ.get("SPACE_ID"):
        app.launch(
            server_name="0.0.0.0",
            server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
            ssr_mode=False,
        )
    else:
        port = int(os.environ.get("PORT", 7860))
        flask_app.run(host="0.0.0.0", port=port)
