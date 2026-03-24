import cv2
import mediapipe as mp
import time
import os
from datetime import datetime
from ultralytics import YOLO
import threading
import pygame 

# ---------------- INIT ----------------
running = False
violations = 0

# ---------------- SNAPSHOT FOLDER ----------------
SNAPSHOT_DIR = "snapshots"
if not os.path.exists(SNAPSHOT_DIR):
    os.makedirs(SNAPSHOT_DIR)

# ---------------- YOLO MODEL ----------------
model = YOLO("yolov8n.pt")

# ---------------- MEDIAPIPE ----------------
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

face_detection = mp_face_detection.FaceDetection(0.5)
face_mesh = mp_face_mesh.FaceMesh()

cap = cv2.VideoCapture(0)

# ---------------- AUDIO ALERT ----------------
pygame.mixer.init()

def play_alert():
    threading.Thread(target=_play_sound, daemon=True).start()

def _play_sound():
    pygame.mixer.music.load("alert.mp3")  # can be mp3 or wav
    pygame.mixer.music.play()

# ---------------- FUNCTIONS ----------------
def start_stream():
    global running
    running = True
    print("Monitoring started ✅")

def stop_stream():
    global running
    running = False
    print("Monitoring stopped ⏹️")

def get_violations():
    return violations

def save_snapshot(frame, status):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{SNAPSHOT_DIR}/{status}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)

# ---------------- MAIN STREAM ----------------
def generate_frames():
    global running, violations

    while True:

        if not running:
            time.sleep(0.1)
            continue

        success, frame = cap.read()
        if not success:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        status = "NORMAL"
        color = (0, 255, 0)

        # ---------------- FACE DETECTION ----------------
        results = face_detection.process(rgb)
        face_count = len(results.detections) if results.detections else 0

        if face_count == 0:
            status = "NO FACE"
            color = (0, 0, 255)
            violations += 1
            save_snapshot(frame, status)
            play_alert()

        elif face_count > 1:
            status = "MULTIPLE FACES"
            color = (0, 0, 255)
            violations += 1
            save_snapshot(frame, status)
            play_alert()

        # ---------------- EYE TRACKING ----------------
        mesh_results = face_mesh.process(rgb)

        if mesh_results.multi_face_landmarks:
            for face_landmarks in mesh_results.multi_face_landmarks:
                # Example: left eye landmark 33, right eye landmark 263
                lx = int(face_landmarks.landmark[33].x * w)
                rx = int(face_landmarks.landmark[263].x * w)

                if abs(lx - rx) > 100:  # looking away threshold
                    status = "LOOKING AWAY"
                    color = (0, 0, 255)
                    violations += 1
                    save_snapshot(frame, status)
                    play_alert()

        # ---------------- PHONE DETECTION ----------------
        results_yolo = model(frame, imgsz=320, verbose=False)[0]

        for box in results_yolo.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label == "cell phone":
                status = "PHONE DETECTED"
                color = (0, 0, 255)
                violations += 1
                save_snapshot(frame, status)
                play_alert()

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,255), 2)

        # ---------------- DISPLAY ----------------
        cv2.rectangle(frame, (10, 10), (450, 120), color, -1)
        cv2.putText(frame, f"Status: {status}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(frame, f"Violations: {violations}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        # ---------------- STREAM ----------------
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')