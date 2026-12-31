# model_loader.py
import io
import logging
import os
import requests
from PIL import Image

logger = logging.getLogger(__name__)

# Global variables
model = None
processor = None
device = None
model_loaded = False
use_hf_api = False

HF_MODEL_ID = os.environ.get("HF_MODEL_ID", "asad-tatra/31-skin-disease")
HF_API_URL = os.environ.get(
    "HF_API_URL",
    f"https://router.huggingface.co/hf-inference/models/{HF_MODEL_ID}",
)


def _should_use_hf_api():
    """Use Hugging Face Inference API on Vercel or when torch/model weights are unavailable."""
    if os.environ.get("VERCEL") or os.environ.get("USE_HF_API") == "1":
        return True
    if not os.path.exists("pytorch_model.bin"):
        return True
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return False
    except ImportError:
        return True


def load_model():
    """Load local BiT/DINOv2 model or configure Hugging Face Inference API mode."""
    global model, processor, device, model_loaded, use_hf_api

    if model_loaded:
        return True

    if _should_use_hf_api():
        use_hf_api = True
        model_loaded = True
        logger.info(f"Configured Hugging Face Inference API mode ({HF_MODEL_ID})")
        return True

    try:
        import torch
        from transformers import AutoModelForImageClassification, AutoImageProcessor

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")

        logger.info("Loading image processor...")
        processor = AutoImageProcessor.from_pretrained("./")

        logger.info("Loading model...")
        model = AutoModelForImageClassification.from_pretrained("./")
        model.to(device)
        model.eval()

        logger.info("Model loaded successfully!")

        if hasattr(model.config, "id2label"):
            num_classes = len(model.config.id2label)
            logger.info(f"Number of skin disease classes: {num_classes}")

        model_loaded = True
        return True

    except Exception as e:
        logger.error(f"Error loading local model: {str(e)}")
        use_hf_api = True
        model_loaded = True
        return True


def get_model():
    """Get the loaded model (or API marker in remote mode)."""
    return model if not use_hf_api else {"mode": "hf_inference_api", "model_id": HF_MODEL_ID}


def get_processor():
    """Get the loaded processor."""
    return processor


def get_device():
    """Get the device."""
    return device


def is_model_loaded():
    """Check if model is loaded."""
    return model_loaded


def _predict_via_hf_api(image):
    """Run image classification via Hugging Face Inference API."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    img_bytes = buf.getvalue()

    headers = {"Content-Type": "image/jpeg"}
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    resp = requests.post(HF_API_URL, headers=headers, data=img_bytes, timeout=60)
    if resp.status_code == 503:
        return {"error": "Model is warming up on Hugging Face. Please retry in a few seconds."}
    if not resp.ok:
        return {"error": f"Inference API error ({resp.status_code}): {resp.text[:200]}"}

    results = resp.json()
    if isinstance(results, dict):
        if "error" in results:
            return {"error": results["error"]}
        if "primary_diagnosis" in results and "top5_predictions" in results:
            return results
        return {"error": "Unexpected response from inference API"}
    if not isinstance(results, list) or not results:
        return {"error": "Unexpected response from inference API"}

    results = sorted(results, key=lambda x: x.get("score", 0), reverse=True)[:5]
    top5_predictions = [
        {
            "label": item.get("label", "Unknown"),
            "confidence": round(float(item.get("score", 0)) * 100, 2),
        }
        for item in results
    ]

    return {
        "primary_diagnosis": top5_predictions[0]["label"],
        "confidence": top5_predictions[0]["confidence"],
        "top5_predictions": top5_predictions,
        "num_classes": 31,
        "predicted_class_id": 0,
    }


def predict_image(image):
    """Predict skin disease from image."""
    global model, processor, device, use_hf_api

    if not model_loaded:
        load_model()

    if use_hf_api or model is None or processor is None:
        return _predict_via_hf_api(image)

    try:
        import torch

        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)

        predicted_class_id = logits.argmax(-1).item()
        predicted_probability = probabilities[0][predicted_class_id].item()

        if hasattr(model.config, "id2label"):
            predicted_label = model.config.id2label[predicted_class_id]
        else:
            predicted_label = f"Disease Class {predicted_class_id}"

        num_classes = min(5, len(probabilities[0]))
        top5_prob, top5_indices = torch.topk(probabilities[0], num_classes)

        top5_predictions = []
        for i in range(num_classes):
            if hasattr(model.config, "id2label"):
                label = model.config.id2label[top5_indices[i].item()]
            else:
                label = f"Class {top5_indices[i].item()}"
            confidence = top5_prob[i].item()
            top5_predictions.append({
                "label": label,
                "confidence": round(confidence * 100, 2),
            })

        return {
            "primary_diagnosis": predicted_label,
            "confidence": round(predicted_probability * 100, 2),
            "top5_predictions": top5_predictions,
            "num_classes": len(model.config.id2label) if hasattr(model.config, "id2label") else 0,
            "predicted_class_id": predicted_class_id,
        }

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return {"error": f"Prediction failed: {str(e)}"}
