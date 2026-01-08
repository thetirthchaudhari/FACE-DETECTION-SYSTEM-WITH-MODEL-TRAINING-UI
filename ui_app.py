import tkinter as tk
from tkinter import messagebox
import cv2
import os
import numpy as np

# ---------------- CONFIG ----------------
DATASET_PATH = "dataset"
PERSON_NAME = "tirth"
MODEL_FILE = "face_model.yml"

# ----------------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------- CAPTURE DATASET ----------
def capture_faces(name):
    save_path = os.path.join(DATASET_PATH, name)
    os.makedirs(save_path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0

    messagebox.showinfo("Info", "Press 'S' to save image\nPress 'Q' to quit")

    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        cv2.imshow("Capture Faces", frame)
        key = cv2.waitKey(1)

        if key == ord('s') and len(faces) > 0:
            count += 1
            cv2.imwrite(f"{save_path}/{count}.jpg", face)

        if key == ord('q') or count >= 30:
            break

    cap.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Done", f"{count} images captured!")

# ---------- TRAIN MODEL ----------
def train_model():
    faces = []
    labels = []
    label_map = {}

    current_label = 0
    SIZE = (200, 200)

    for person in os.listdir(DATASET_PATH):
        person_path = os.path.join(DATASET_PATH, person)

        if not os.path.isdir(person_path):
            continue


        if person not in label_map:
            label_map[person] = current_label
            current_label += 1

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, SIZE)   # 🔥 FIX

            faces.append(img)
            labels.append(label_map[person])

    faces = np.array(faces, dtype="uint8")
    labels = np.array(labels)

    model = cv2.face.LBPHFaceRecognizer_create()
    model.train(faces, labels)
    model.save(MODEL_FILE)

    messagebox.showinfo("Training", "Model trained successfully!")
# ---------- FACE RECOGNITION ----------
def recognize_face():
    if not os.path.exists(MODEL_FILE):
        messagebox.showerror("Error", "Train the model first!")
        return

    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(MODEL_FILE)

    labels = {0: PERSON_NAME}

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            label, confidence = model.predict(face)

            name = labels.get(label, "Unknown")
            text = f"{name} ({int(confidence)})"

            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------- UI ----------
root = tk.Tk()
root.title("Face Recognition System")
root.geometry("400x350")

tk.Label(root, text="Face Recognition System", font=("Arial", 16)).pack(pady=10)

tk.Label(root, text="Enter Person Name:").pack()
name_entry = tk.Entry(root, width=30)
name_entry.pack(pady=5)

def capture_faces_ui():
    name = name_entry.get().strip()
    if name == "":
        messagebox.showerror("Error", "Please enter a name")
        return
    capture_faces(name)  

tk.Button(root, text="Capture Dataset", width=25, command=capture_faces_ui).pack(pady=10)
tk.Button(root, text="Train Model", width=25, command=train_model).pack(pady=10)
tk.Button(root, text="Start Recognition", width=25, command=recognize_face).pack(pady=10)

tk.Label(root, text="Press Q to exit camera", font=("Arial", 10)).pack(pady=20)

root.mainloop()