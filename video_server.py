import os
import sys
from flask import Flask, send_from_directory

app = Flask(__name__)
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

# Enable CORS and Range Support
@app.after_request
def after_request(response):
    response.headers.add('Accept-Ranges', 'bytes')
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory(STATIC_DIR, filename, conditional=True)

if __name__ == '__main__':
    PORT = 8555
    os.makedirs(STATIC_DIR, exist_ok=True)
    
    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR) # Sadece hataları yaz, gereksiz log çıkmaması için
    
    print(f"Starting dedicated Flask video server at port {PORT}...")
    try:
        app.run(host='0.0.0.0', port=PORT, threaded=True, debug=False, use_reloader=False)
    except Exception as e:
        print(f"Failed to start server on port {PORT}: {e}")
        sys.exit(0)
