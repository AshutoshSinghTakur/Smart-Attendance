import cv2
import numpy as np
import os

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()

dataset_path = "dataset"
trainer_path = "trainer"
os.makedirs(trainer_path, exist_ok=True)

def get_images_and_labels(path):
    face_samples = []
    ids = []

    for folder in os.listdir(path):
        folder_path = os.path.join(path, folder)

        if not os.path.isdir(folder_path):
            continue

        # Folder format: ID_Name  -> extract ID
        student_id = int(folder.split("_")[0])

        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            faces = face_detector.detectMultiScale(img, 1.3, 5)

            for (x, y, w, h) in faces:
                face_samples.append(img[y:y+h, x:x+w])
                ids.append(student_id)

    return face_samples, ids

print("[INFO] Training model...")

faces, ids = get_images_and_labels(dataset_path)

recognizer.train(faces, np.array(ids))
recognizer.save(os.path.join(trainer_path, "trainer.yml"))

print(f"✅ Training completed! Total faces trained: {len(faces)}")
print("✅ Model saved at trainer/trainer.yml")
