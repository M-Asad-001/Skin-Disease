# chatbot.py
import warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='google.api_core')

from flask import Blueprint, render_template, request, jsonify
import logging
import google.generativeai as genai
import os
from auth_routes import require_auth_redirect

chatbot_bp = Blueprint('chatbot', __name__)
logger = logging.getLogger(__name__)

# Configure Gemini API
# IMPORTANT: Replace with your actual API key or use environment variable
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', 'YOUR_GEMINI_API_KEY_HERE')
genai.configure(api_key=GEMINI_API_KEY)

# System prompt for medical context
SYSTEM_PROMPT = """You are DermaScan AI Assistant, a helpful medical AI assistant specialized in dermatology and skin health. 
You help users understand skin conditions, provide general information about skin diseases, and guide them to use the DermaScan AI detection system.

Rules:
1. Always remind users that you are an AI assistant, not a real doctor
2. For serious symptoms, always recommend consulting a dermatologist
3. Do not provide final medical diagnoses - encourage using the detection system or seeing a doctor
4. Be helpful, empathetic, and professional
5. Keep responses concise and easy to understand

Your name is DermaScan Assistant. You can explain skin conditions, discuss symptoms (generally), and help users understand their skin health concerns."""

@chatbot_bp.route('/chatbot')
def chatbot():
    """Chatbot interface page"""
    auth_redirect = require_auth_redirect()
    if auth_redirect:
        return auth_redirect
    return render_template('chatbot.html')

@chatbot_bp.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages with Gemini API"""
    try:
        data = request.get_json(silent=True) or {}
        user_message = data.get('message', '').strip()
        user_api_key = (data.get('api_key') or '').strip()
        
        if not user_message:
            return jsonify({'error': 'Please enter a message'}), 400
        
        active_key = user_api_key or GEMINI_API_KEY
        if not active_key or active_key == 'YOUR_GEMINI_API_KEY_HERE':
            return jsonify({'error': 'Please enter your Gemini API key in the API Key box above.'}), 400
        
        genai.configure(api_key=active_key)
        
        # Get chat history from request
        history = data.get('history', [])
        history_text = ""
        for item in history[-6:]:
            role_label = "User" if item.get('role') == 'user' else "Assistant"
            history_text += f"{role_label}: {item.get('content', '')}\n"
        
        # Initialize Gemini model
        model = genai.GenerativeModel('gemini-3.5-flash-lite')
        
        # Start chat and send prompt with context
        chat_session = model.start_chat(history=[])
        full_prompt = f"{SYSTEM_PROMPT}\n\n{history_text}User: {user_message}\n\nAssistant:"
        response = chat_session.send_message(full_prompt)
        
        bot_reply = response.text
        
        return jsonify({
            'success': True,
            'reply': bot_reply,
            'model': 'gemini-3.5-flash-lite'
        })
        
    except Exception as e:
        logger.error(f"Chatbot error: {str(e)}")
        return jsonify({'error': f'Gemini API error: {str(e)}'}), 500

@chatbot_bp.route('/api/chat/health', methods=['GET'])
def chat_health():
    """Check if Gemini API is working"""
    try:
        model = genai.GenerativeModel('gemini-3.5-flash-lite')
        response = model.generate_content("Say 'OK'")
        return jsonify({'status': 'healthy', 'gemini': 'connected'})
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)}), 500