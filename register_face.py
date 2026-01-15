import cv2
import os

# Create directory if not exists
os.makedirs('dataset/faces', exist_ok=True)

def register():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    name = input("Enter the name of the person: ")
    user_folder = f"dataset/faces/{name}"
    os.makedirs(user_folder, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0
    print("Capturing face images... Please look at the camera.")

    while count < 30:
        success, frame = cap.read()
        if not success: break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            # Crop and save the face image
            face_img = frame[y:y+h, x:x+w]
            cv2.imwrite(f"{user_folder}/{name}_{count}.jpg", face_img)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.imshow("Registering Face", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Successfully registered {name}")

if __name__ == "__main__":
    register()