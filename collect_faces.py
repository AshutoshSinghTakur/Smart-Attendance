import cv2
import os

# Haar cascade face detector
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

student_id = input("Enter Student ID (Example: 1): ")
student_name = input("Enter Student Name (Example: Ashutosh): ")

folder_name = f"{student_id}_{student_name}"
dataset_path = os.path.join("dataset", folder_name)
os.makedirs(dataset_path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

print("\n[INFO] Capturing faces... Look at camera properly.")
print("[INFO] Press Q to stop early.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200, 200))

        file_path = os.path.join(dataset_path, f"{count}.jpg")
        cv2.imwrite(file_path, face_img)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Saved: {count}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Collect Faces", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    if count >= 40:  # capture 40 images
        break

cap.release()
cv2.destroyAllWindows()

print(f"\n✅ DONE! Captured {count} images for {student_name}")
