# model_loader.py
import logging
import os
import torch
from PIL import Image

logger = logging.getLogger(__name__)

try:
    import spaces
    gpu_decorator = spaces.GPU
except Exception:
    gpu_decorator = lambda fn: fn

# Global variables
model = None
processor = None
model_loaded = False

HF_MODEL_ID = os.environ.get("HF_MODEL_ID", "asad-tatra/31-skin-disease")


def load_model():
    """Load skin disease classification model from local folder or Hugging Face Hub."""
    global model, processor, model_loaded

    if model_loaded:
        return True

    try:
        from transformers import AutoModelForImageClassification, AutoImageProcessor

        source = "./" if os.path.exists("pytorch_model.bin") else HF_MODEL_ID
        logger.info(f"Loading image processor & model from: {source}")

        processor = AutoImageProcessor.from_pretrained(source)
        model = AutoModelForImageClassification.from_pretrained(source)
        model.eval()

        if hasattr(model.config, "id2label"):
            logger.info(f"Number of skin disease classes: {len(model.config.id2label)}")

        model_loaded = True
        return True

    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False


def get_model():
    """Get the loaded model."""
    return model


def get_processor():
    """Get the loaded processor."""
    return processor


def get_device():
    """Get the active device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_model_loaded():
    """Check if model is loaded."""
    return model_loaded


@gpu_decorator
def _run_inference(image):
    """Run forward pass (executed on ZeroGPU when hosted on HF Spaces)."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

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


def predict_image(image):
    """Predict skin disease from a PIL Image."""
    if not model_loaded:
        load_model()

    if model is None or processor is None:
        return {"error": "Model not loaded properly"}

    try:
        return _run_inference(image)
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return {"error": f"Prediction failed: {str(e)}"}
