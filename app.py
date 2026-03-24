import os
from flask import Flask, render_template, Response, request, jsonify
from proctor import generate_frames, start_stream, stop_stream, get_violations

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
template_path = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=template_path)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start')
def start():
    start_stream()
    return jsonify({"status": "started"})

@app.route('/stop')
def stop():
    stop_stream()
    return jsonify({"status": "stopped"})

@app.route('/stats')
def stats():
    return jsonify({"violations": get_violations()})

if __name__ == "__main__":
    app.run(debug=True)