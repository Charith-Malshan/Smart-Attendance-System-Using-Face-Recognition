import os
import sys


try:
    import face_recognition_models
    
    os.environ['FACE_RECOGNITION_MODELS'] = os.path.dirname(face_recognition_models.__file__)
except Exception as e:
    print(f"Error finding models: {e}")

import cv2
import face_recognition
import pickle
import numpy as np
from datetime import datetime

# Path settings
DATASET_PATH = 'dataset/faces'
ENCODING_PATH = 'encodings/face_encodings.pkl'
ATTENDANCE_PATH = 'attendance/attendance.csv'

os.makedirs('encodings', exist_ok=True)
os.makedirs('attendance', exist_ok=True)

def generate_encodings():
    known_encodings = []
    known_names = []
    print("Encoding images... Please wait.")
    
    if not os.path.exists(DATASET_PATH) or not os.listdir(DATASET_PATH):
        print("Error: No images found in dataset/faces.")
        return False

    for name in os.listdir(DATASET_PATH):
        person_folder = os.path.join(DATASET_PATH, name)
        if not os.path.isdir(person_folder): continue
        for img_name in os.listdir(person_folder):
            img_path = os.path.join(person_folder, img_name)
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(name)

    with open(ENCODING_PATH, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)
    print("Encodings saved!")
    return True

def mark_attendance(name):
    date_str = datetime.now().strftime('%Y-%m-%d')
    time_str = datetime.now().strftime('%H:%M:%S')
    if not os.path.exists(ATTENDANCE_PATH):
        with open(ATTENDANCE_PATH, 'w') as f:
            f.write('Name,Date,Time\n')
    
    # Duplicate check
    with open(ATTENDANCE_PATH, 'r') as f:
        if any(name in line and date_str in line for line in f):
            return

    with open(ATTENDANCE_PATH, 'a') as f:
        f.write(f'{name},{date_str},{time_str}\n')
        print(f"Marked: {name}")

def run_recognition():
    if not os.path.exists(ENCODING_PATH):
        if not generate_encodings(): return

    with open(ENCODING_PATH, "rb") as f:
        data = pickle.load(f)

    cap = cv2.VideoCapture(0)
    print("Starting Camera...")

    while True:
        success, frame = cap.read()
        if not success: break
        
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(data["encodings"], face_encoding, 0.5)
            name = "Unknown"
            face_distances = face_recognition.face_distance(data["encodings"], face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = data["names"][best_match_index]
                    mark_attendance(name)

            top, right, bottom, left = top*4, right*4, bottom*4, left*4
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow('Attendance System', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_recognition()