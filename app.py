from flask import Flask, render_template, request
from flask_socketio import SocketIO
import cv2
import base64
import time
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Point, Polygon
import threading
import os
from dotenv import load_dotenv
from twilio.rest import Client
from deepface import DeepFace
import pandas as pd
from flask import request, jsonify
try:
    from playsound import playsound
except ImportError:
    playsound = None

# Load Twilio credentials from .env
load_dotenv()
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_TOKEN = os.getenv("TWILIO_TOKEN")
TWILIO_FROM = os.getenv("TWILIO_FROM")
TWILIO_TO = os.getenv("TWILIO_TO")

twilio_client = Client(TWILIO_SID, TWILIO_TOKEN) if all([TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, TWILIO_TO]) else None

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='threading')

model = YOLO("yolov5su.pt")
PERSON_CLASS_ID = 0
CAMERA_URL = 0

alert_system_enabled = False
alert_sent = False

use_user_polygon = False
user_polygon_coords = None
user_polygon_polygon = None
default_zone_coords = [(100, 100), (500, 100), (500, 400), (100, 400)]
default_zone_polygon = Polygon(default_zone_coords)

def buzz_alarm():
    if playsound and os.path.exists("alarm.mp3"):
        playsound("alarm.mp3")

def make_phone_call(message="An alert was triggered from your security system."):
    if twilio_client:
        try:
            call = twilio_client.calls.create(
                to=TWILIO_TO,
                from_=TWILIO_FROM,
                twiml=f'<Response><Say>{message}</Say></Response>'
            )
            print(f"Twilio call initiated successfully: {call.sid}")
        except Exception as e:
            print(f"Error making Twilio call: {e}")
    else:
        print("Skipping phone call: Twilio client not configured.")

@socketio.on('toggle_alert_system')
def handle_alert_toggle(data):
    global alert_system_enabled
    alert_system_enabled = data.get('enabled', False)
    print(f"Alert system has been {'ENABLED' if alert_system_enabled else 'DISABLED'}.")

@socketio.on('sos_triggered')
def handle_sos_triggered(data):
    message = data.get('message', 'SOS Alert!')
    location = data.get('location', None)

    print(f"🚨 MANUAL SOS TRIGGERED: {message}")
    if location:
        print(f"Location: {location['latitude']}, {location['longitude']}")

    threading.Thread(target=buzz_alarm).start()
    threading.Thread(target=make_phone_call, args=("This is an emergency SOS alert.",)).start()

    socketio.emit('sos_alert', {
        'message': message,
        'location': location,
        'timestamp': time.time()
    })

@socketio.on('update_polygon')
def handle_polygon_update(data):
    global user_polygon_coords, user_polygon_polygon, use_user_polygon
    points = data.get('points', [])
    if len(points) >= 3:
        coords = [(int(p['x']), int(p['y'])) for p in points]
        user_polygon_coords = coords
        user_polygon_polygon = Polygon(coords)
        use_user_polygon = True
        print("Updated polygon:", coords)

@socketio.on('clear_polygon')
def handle_polygon_clear(_):
    global user_polygon_coords, user_polygon_polygon, use_user_polygon
    user_polygon_coords = None
    user_polygon_polygon = None
    use_user_polygon = False
    print("Polygon cleared.")

def detect_and_stream():
    global alert_sent
    cap = cv2.VideoCapture(CAMERA_URL)
    if not cap.isOpened():
        print("Camera not accessible.")
        return

    if not os.path.exists("database"):
        os.makedirs("database")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        results = model(frame, verbose=False)
        detections = results[0].boxes
        person_count = 0
        is_person_outside = False

        current_polygon = user_polygon_polygon if use_user_polygon else default_zone_polygon
        current_coords = user_polygon_coords if use_user_polygon else default_zone_coords

        if current_coords:
            pts = np.array(current_coords, np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=2)

        if detections is not None:
            for box in detections:
                if int(box.cls[0]) == PERSON_CLASS_ID:
                    person_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                    point = Point(center_x, center_y)

                    if current_polygon.contains(point):
                        color = (0, 255, 0)
                    else:
                        color = (0, 0, 255)
                        is_person_outside = True

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Face recognition - MULTI face support
        try:
            temp_path = "temp_face.jpg"
            cv2.imwrite(temp_path, frame)
            results = DeepFace.find(img_path=temp_path, db_path="database", enforce_detection=False)

            recognized_names = set()
            if isinstance(results, list):
                for res in results:
                    if not res.empty:
                        identity_path = res.iloc[0]['identity']
                        name = os.path.basename(identity_path).split(".")[0]
                        recognized_names.add(name)

            socketio.emit("recognized_person", {"names": list(recognized_names)})

        except Exception as e:
            print(f"[Face Recognition Error] {e}")
            socketio.emit("recognized_person", {"names": []})

        if is_person_outside and alert_system_enabled:
            cv2.putText(frame, 'ALERT: Person Outside Zone', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if not alert_sent:
                threading.Thread(target=buzz_alarm).start()
                threading.Thread(target=make_phone_call, args=("Alert: A person has entered the restricted zone.",)).start()
                alert_sent = True
        else:
            alert_sent = False

        _, buffer = cv2.imencode('.jpg', frame)
        frame_b64 = base64.b64encode(buffer).decode('utf-8')

        socketio.emit('video_frame', {
            'image': frame_b64,
            'count': person_count,
            'alert': is_person_outside
        })

        socketio.sleep(0.05)
@app.route("/call", methods=["POST"])
def call_route():
    try:
        make_phone_call("An SOS alert has been triggered!")
        return jsonify({"status": "success", "message": "Call initiated"}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
@app.route('/')
def index():
    return render_template('index.html')

if __name__ == '__main__':
    socketio.start_background_task(target=detect_and_stream)
    socketio.run(app, host='0.0.0.0', port=5000)
