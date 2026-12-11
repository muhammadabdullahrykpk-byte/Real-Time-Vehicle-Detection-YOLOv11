import os
import cv2
import time
import threading
from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from ultralytics import YOLO

app = Flask(__name__)

# Global state
class ProcessingState:
    def __init__(self):
        self.lock = threading.Lock()
        self.status = "idle"  # idle, running, completed, stopped, error
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 0.0
        self.elapsed_time = 0.0
        self.current_detections = {}
        self.detections_history = []  # list of dicts: {'frame': i, 'detections': {class_name: count}}
        self.output_filename = "output_annotated.mp4"
        self.latest_encoded_frame = None
        self.stop_requested = False
        self.error_message = ""

state = ProcessingState()

WORKSPACE_DIR = os.path.abspath(os.path.dirname(__file__))

def get_workspace_files(extensions):
    files = []
    for f in os.listdir(WORKSPACE_DIR):
        if any(f.lower().endswith(ext) for ext in extensions):
            files.append(f)
    return files

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/config', methods=['GET'])
def get_config():
    models = get_workspace_files(['.pt'])
    videos = get_workspace_files(['.mp4', '.avi', '.mov', '.mkv'])
    # Ensure default model best.pt is first if available
    if "best.pt" in models:
        models.remove("best.pt")
        models.insert(0, "best.pt")
    
    return jsonify({
        "models": models,
        "videos": videos,
        "default_model": models[0] if models else None,
        "default_video": videos[0] if videos else None
    })

@app.route('/api/status', methods=['GET'])
def get_status():
    with state.lock:
        return jsonify({
            "status": state.status,
            "current_frame": state.current_frame,
            "total_frames": state.total_frames,
            "fps": round(state.fps, 1),
            "elapsed_time": round(state.elapsed_time, 1),
            "current_detections": state.current_detections,
            "detections_history": state.detections_history[-100:],  # limit to last 100 for graph performance
            "output_file": state.output_filename if state.status == "completed" else None,
            "error_message": state.error_message
        })

def video_processing_thread(model_name, video_name, conf_threshold, frame_limit):
    global state
    
    video_path = os.path.join(WORKSPACE_DIR, video_name)
    model_path = os.path.join(WORKSPACE_DIR, model_name)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        with state.lock:
            state.status = "error"
            state.error_message = f"Failed to open video file: {video_name}"
        return
        
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_limit > 0:
        total = min(total, frame_limit)
        
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
        
    with state.lock:
        state.total_frames = total
        state.current_frame = 0
        state.fps = 0.0
        state.elapsed_time = 0.0
        state.detections_history = []
        state.current_detections = {}
        state.latest_encoded_frame = None
        state.stop_requested = False
        state.error_message = ""
        state.status = "running"
        
    try:
        model = YOLO(model_path)
    except Exception as e:
        with state.lock:
            state.status = "error"
            state.error_message = f"Failed to load YOLO model: {str(e)}"
        cap.release()
        return

    # Use standard MP4V codec which is supported almost everywhere
    output_path = os.path.join(WORKSPACE_DIR, state.output_filename)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    start_time = time.time()
    frame_idx = 0
    
    try:
        while cap.isOpened() and frame_idx < total:
            with state.lock:
                if state.stop_requested:
                    state.status = "stopped"
                    break
                    
            ret, frame = cap.read()
            if not ret:
                break
                
            # Perform prediction
            results = model.predict(source=frame, conf=conf_threshold, verbose=False)
            
            # Count classes in current frame
            # UA-DETRAC dataset categories typically are: car, bus, van, truck etc.
            current_counts = {}
            if len(results) > 0:
                boxes = results[0].boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = model.names.get(cls_id, f"class_{cls_id}")
                    current_counts[cls_name] = current_counts.get(cls_name, 0) + 1
            
            annotated_frame = results[0].plot()
            out.write(annotated_frame)
            
            # Encode frame for live preview streaming
            ret_enc, jpeg = cv2.imencode('.jpg', annotated_frame)
            if ret_enc:
                with state.lock:
                    state.latest_encoded_frame = jpeg.tobytes()
            
            frame_idx += 1
            curr_time = time.time()
            elapsed = curr_time - start_time
            curr_fps = frame_idx / elapsed if elapsed > 0 else 0.0
            
            with state.lock:
                state.current_frame = frame_idx
                state.elapsed_time = elapsed
                state.fps = curr_fps
                state.current_detections = current_counts
                state.detections_history.append({
                    "frame": frame_idx,
                    "detections": current_counts
                })
                
        # Finish up
        cap.release()
        out.release()
        
        with state.lock:
            if state.status == "running":
                state.status = "completed"
                
    except Exception as e:
        cap.release()
        if 'out' in locals():
            out.release()
        with state.lock:
            state.status = "error"
            state.error_message = f"Error during processing: {str(e)}"

@app.route('/api/start', methods=['POST'])
def start_processing():
    global state
    with state.lock:
        if state.status == "running":
            return jsonify({"success": False, "message": "Detection is already running."}), 400
            
    data = request.json or {}
    model_name = data.get("model", "best.pt")
    video_name = data.get("video", "")
    conf_threshold = float(data.get("conf", 0.3))
    frame_limit = int(data.get("frame_limit", 200)) # default limit to 200 frames for quick runs
    
    if not video_name:
        return jsonify({"success": False, "message": "No video selected."}), 400
        
    # Start background processing thread
    thread = threading.Thread(
        target=video_processing_thread,
        args=(model_name, video_name, conf_threshold, frame_limit)
    )
    thread.daemon = True
    thread.start()
    
    return jsonify({"success": True, "message": "Processing started."})

@app.route('/api/stop', methods=['POST'])
def stop_processing():
    global state
    with state.lock:
        if state.status == "running":
            state.stop_requested = True
            return jsonify({"success": True, "message": "Stop requested."})
        return jsonify({"success": False, "message": "Detection is not running."}), 400

@app.route('/video_feed')
def video_feed():
    def gen():
        # Keep track of last frame index yielded to prevent duplicate yielding
        last_frame_seen = -1
        while True:
            time.sleep(0.03) # ~30 fps cap
            with state.lock:
                if state.status not in ["running", "completed"]:
                    # yield a placeholder or break
                    break
                if state.latest_encoded_frame is not None and state.current_frame != last_frame_seen:
                    last_frame_seen = state.current_frame
                    frame_bytes = state.latest_encoded_frame
                else:
                    continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/download')
def download_file():
    output_path = os.path.join(WORKSPACE_DIR, state.output_filename)
    if os.path.exists(output_path):
        return send_from_directory(WORKSPACE_DIR, state.output_filename, as_attachment=True)
    return jsonify({"success": False, "message": "Output file not found."}), 404

if __name__ == '__main__':
    # Listen on localhost, port 5000
    app.run(host='127.0.0.1', port=5000, debug=True)
