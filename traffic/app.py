import os
import sys
import cv2
import threading
import time
import logging
from flask import Flask, request, jsonify, Response, render_template
from werkzeug.utils import secure_filename
from ultralytics import YOLO

# Mute ultralytics YOLO warnings
logging.getLogger("ultralytics").setLevel(logging.ERROR)

app = Flask(__name__, template_folder='.')
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ----------------------------------------------------
# AI & ALGORITHM LOGIC
# ----------------------------------------------------
def decide_green_signal(lane_counts):
    """
    Decides which lane gets the green signal based on densities and emergency priorities.
    """
    emergency_lanes = []
    for lane_id, counts in lane_counts.items():
        if counts["emergency"] > 0:
            emergency_lanes.append((lane_id, counts["emergency"]))
    
    # Priority explicitly to emergency vehicles
    if emergency_lanes:
        emergency_lanes.sort(key=lambda x: x[1], reverse=True)
        return emergency_lanes[0][0]
    
    # Standard weighted score
    highest_score = -1
    best_lane = "1"
    for lane_id, counts in lane_counts.items():
        score = counts["vehicles"] + (counts["pedestrians"] * 1.5)
        if score > highest_score:
            highest_score = score
            best_lane = lane_id
            
    return best_lane

class TrafficManager:
    def __init__(self):
        self.model = YOLO("yolov8n.pt")
        # COCO Classes: 0: person, 2: car, 3: motorcycle, 5: bus, 7: truck
        self.vehicle_classes = [2, 3, 5, 7]
        self.pedestrian_classes = [0]
        
        self.video_paths = {}
        self.caps = {}
        self.latest_frames = {"1": None, "2": None, "3": None, "4": None}
        self.counts = {
            "1": {"vehicles": 0, "pedestrians": 0, "emergency": 0},
            "2": {"vehicles": 0, "pedestrians": 0, "emergency": 0},
            "3": {"vehicles": 0, "pedestrians": 0, "emergency": 0},
            "4": {"vehicles": 0, "pedestrians": 0, "emergency": 0}
        }
        self.active_green_lane = "1"
        self.running = False
        self.thread = None

    def start_processing(self, video_paths):
        self.running = False
        if self.thread:
            self.thread.join()

        self.video_paths = video_paths
        for k, v in self.video_paths.items():
            if v:
                self.caps[k] = cv2.VideoCapture(v)
            else:
                self.caps[k] = None

        self.running = True
        self.thread = threading.Thread(target=self._process_loop, daemon=True)
        self.thread.start()

    def _process_loop(self):
        while self.running:
            for lane_id in ["1", "2", "3", "4"]:
                cap = self.caps.get(lane_id)
                if not cap or not cap.isOpened():
                    self.counts[lane_id] = {"vehicles": 0, "pedestrians": 0, "emergency": 0}
                    continue

                ret, frame = cap.read()
                if not ret:
                    # Loop the video for continuous playback
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if not ret:
                        continue
                
                frame = cv2.resize(frame, (640, 480))
                results = self.model(frame, verbose=False)
                
                v_count = 0
                p_count = 0
                e_count = 0
                
                annotated_frame = results[0].plot()

                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    if cls_id in self.vehicle_classes:
                        v_count += 1
                        # Flagging some trucks (class 7) as emergency conditionally as a proxy demonstration
                        if cls_id == 7 and float(box.conf[0]) > 0.8:
                             e_count += 1
                             v_count -= 1 
                             
                    elif cls_id in self.pedestrian_classes:
                        p_count += 1

                self.counts[lane_id] = {"vehicles": v_count, "pedestrians": p_count, "emergency": e_count}
                
                overlay_text = f"V:{v_count} P:{p_count} E:{e_count}"
                cv2.putText(annotated_frame, overlay_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                ret, buffer = cv2.imencode('.jpg', annotated_frame)
                if ret:
                    self.latest_frames[lane_id] = buffer.tobytes()

            self.active_green_lane = decide_green_signal(self.counts)
            time.sleep(0.01)
            
    def get_frame(self, lane_id):
        return self.latest_frames.get(lane_id)
        
    def get_status(self):
        return {
            "active_green_lane": self.active_green_lane,
            "counts": self.counts
        }

manager = TrafficManager()

# ----------------------------------------------------
# FLASK BACKEND ROUTING
# ----------------------------------------------------
@app.route('/')
def index():
    # Flask serves this from the current directory
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    if 'video1' not in request.files or 'video2' not in request.files or 'video3' not in request.files or 'video4' not in request.files:
        return jsonify({'error': 'Missing one or more video files (video1 to video4)'}), 400

    videos = [request.files['video1'], request.files['video2'], request.files['video3'], request.files['video4']]
    video_paths = {}

    for i, video in enumerate(videos, start=1):
        if video.filename == '':
            return jsonify({'error': f'No selected file for video {i}'}), 400
        
        filename = secure_filename(video.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"lane{i}_{filename}")
        video.save(filepath)
        video_paths[str(i)] = filepath

    print("Videos uploaded successfully. Starting AI processing...")
    manager.start_processing(video_paths)
    
    return jsonify({'message': 'Processing started successfully.'})

@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify(manager.get_status())

def generate_frames(lane_id):
    while True:
        frame = manager.get_frame(lane_id)
        if frame is None:
            time.sleep(0.1)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed/<lane_id>')
def video_feed(lane_id):
    if lane_id not in ["1", "2", "3", "4"]:
        return "Invalid Lane", 400
    return Response(generate_frames(lane_id), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, threaded=True, port=8000)