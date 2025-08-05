from flask import Flask, render_template
from flask_socketio import SocketIO
import cv2
import base64
import time
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Point, Polygon
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*')  # Removed async_mode=‘threading’ to allow eventlet

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

danger_zone = Polygon([
    (50, 50),
    (600, 50),
    (600, 400),
    (50, 400)
])

@app.route('/')
def index():
    return render_template('index.html')

def detect_and_stream():
    while True:
        success, frame = cap.read()
        if not success:
            continue

        results = model.predict(frame, conf=0.5)
        danger = False

        for result in results:
            for box in result.boxes:
                if int(box.cls[0]) == 0:  # class 0 = person
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    center = Point((x1 + x2) / 2, (y1 + y2) / 2)
                    if danger_zone.contains(center):
                        danger = True
                        cv2.putText(frame, "Danger!", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.rectangle(frame, (x1, y1), (x2, y2),
                                  (0, 255, 0), 2)

        pts = np.array(danger_zone.exterior.coords, np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

        _, buffer = cv2.imencode('.jpg', frame)
        encoded_frame = base64.b64encode(buffer).decode('utf-8')
        socketio.emit('video_frame', {'frame': encoded_frame, 'danger': danger})

        time.sleep(0.05)  # ~20 FPS

if __name__ == '__main__':
    socketio.start_background_task(target=detect_and_stream)
    port = int(os.environ.get("PORT", 5000))
    socketio.run(app, host='0.0.0.0', port=port)
