# utils.py
import re
import base64
from PIL import Image
from io import BytesIO

def decode_base64_image(base64_string):
    """Decode base64 image data"""
    if base64_string.startswith('data:image'):
        base64_string = re.sub('^data:image/.+;base64,', '', base64_string)
    image_data = base64.b64decode(base64_string)
    return Image.open(BytesIO(image_data))

def allowed_file(filename, allowed_extensions):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

def format_date(timestamp):
    """Format timestamp for display"""
    from datetime import datetime
    if isinstance(timestamp, str):
        timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    return timestamp.strftime("%d/%m/%Y %H:%M:%S")