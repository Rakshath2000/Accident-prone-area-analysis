from flask import Flask, render_template, redirect, url_for, send_from_directory
import subprocess
import threading
import os

app = Flask(__name__)

def run_streamlit():
    subprocess.run(["streamlit", "run", "app.py", "--server.port=8501"])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    # Redirect to Streamlit dashboard
    return redirect('http://localhost:8501')

# Add routes for static files
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

@app.route('/favicon.ico')
def favicon():
    return send_from_directory('static/images', 'favicon.ico')

if __name__ == '__main__':
    # Start Streamlit in a separate thread
    streamlit_thread = threading.Thread(target=run_streamlit)
    streamlit_thread.daemon = True
    streamlit_thread.start()
    
    # Run Flask app
    app.run(port=5000, debug=True) 