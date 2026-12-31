# page_routes.py
from flask import Blueprint, render_template, send_from_directory
import os
from auth_routes import require_auth_redirect

page_bp = Blueprint('pages', __name__)

@page_bp.route('/')
def index():
    try:
        return render_template('index.html')
    except:
        return "<h1>DermaScan AI</h1><p>Welcome to Skin Disease Detection System</p><a href='/detection'>Go to Detection</a>"

@page_bp.route('/dashboard')
def dashboard():
    auth_redirect = require_auth_redirect()
    if auth_redirect:
        return auth_redirect
    try:
        return render_template('dashboard.html')
    except:
        return "<h1>Dashboard</h1><p>Please login to continue</p><a href='/login'>Login</a>"

@page_bp.route('/detection')
def detection():
    auth_redirect = require_auth_redirect()
    if auth_redirect:
        return auth_redirect
    try:
        return render_template('detection.html')
    except:
        return "<h1>Skin Disease Detection</h1><p>Upload an image to detect skin conditions</p>"

@page_bp.route('/url-detection')
def url_detection():
    auth_redirect = require_auth_redirect()
    if auth_redirect:
        return auth_redirect
    try:
        return render_template('url-detection.html')
    except:
        return "<h1>URL Detection</h1><p>Paste an image URL for analysis</p>"

@page_bp.route('/history')
def history():
    auth_redirect = require_auth_redirect()
    if auth_redirect:
        return auth_redirect
    try:
        return render_template('history.html')
    except:
        return "<h1>History</h1><p>Your analysis history will appear here</p>"

@page_bp.route('/disease-library')
def disease_library():
    auth_redirect = require_auth_redirect()
    if auth_redirect:
        return auth_redirect
    try:
        return render_template('disease-library.html')
    except:
        return "<h1>Disease Library</h1><p>31 skin diseases can be detected</p>"

@page_bp.route('/report')
def report():
    auth_redirect = require_auth_redirect()
    if auth_redirect:
        return auth_redirect
    try:
        return render_template('report.html')
    except:
        return "<h1>Report</h1><p>Detailed analysis report will appear here</p>"

@page_bp.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)