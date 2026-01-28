import cv2
import os
import time
import pandas as pd
from datetime import datetime

# ==============================
# Settings
# ==============================
SCAN_DURATION = 15              # Scan window duration (seconds)
SCAN_INTERVAL_SECONDS = 10      # Time gap between scans
CONFIDENCE_LIMIT = 70           # Lower = strict recognition
MAX_SCANS = 5                   # ✅ Only 5 scans total

# ==============================
# Load Face Detector + Recognizer
# ==============================
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

# ==============================
# Attendance Log Folder
# ==============================
LOG_FOLDER = "attendance_logs"
os.makedirs(LOG_FOLDER, exist_ok=True)

# ==============================
# Load Student Mapping (ID -> Name)
# ==============================
def load_students(dataset_path="dataset"):
    mapping = {}
    for folder in os.listdir(dataset_path):
        if "_" in folder:
            sid = int(folder.split("_")[0])
            name = folder.split("_", 1)[1]
            mapping[sid] = name
    return mapping

students_map = load_students()

# ==============================
# Scan Classroom Function
# ==============================
def scan_classroom(duration_seconds=15):
    cap = cv2.VideoCapture(0)
    start_time = time.time()

    present_students = set()

    print("[INFO] Scanning classroom...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200, 200))

            student_id, confidence = recognizer.predict(face_img)

            name = "Unknown"

            if confidence < CONFIDENCE_LIMIT and student_id in students_map:
                name = students_map[student_id]
                present_students.add(name)

            # Draw rectangle + name
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{name}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(frame, f"Present: {len(present_students)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("Smart Attendance (OpenCV)", frame)

        # Quit manually
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # Stop after duration
        if time.time() - start_time > duration_seconds:
            break

    cap.release()
    cv2.destroyAllWindows()

    return present_students

# ==============================
# Save Attendance Log
# ==============================
def save_log(students_set, scan_time):
    file_name = f"attendance_{scan_time.strftime('%Y-%m-%d')}.csv"
    file_path = os.path.join(LOG_FOLDER, file_name)

    rows = []
    for student in sorted(students_set):
        rows.append({
            "Name": student,
            "Time": scan_time.strftime("%H:%M:%S"),
            "Date": scan_time.strftime("%Y-%m-%d"),
            "Status": "Present"
        })

    df_new = pd.DataFrame(rows)

    if os.path.exists(file_path):
        df_old = pd.read_csv(file_path)
        df_final = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_final = df_new

    df_final.to_csv(file_path, index=False)

    print(f"✅ Saved attendance log: {file_path}")

# ==============================
# Compare Attendance Changes
# ==============================
def compare(prev_set, curr_set):
    decreased = prev_set - curr_set
    increased = curr_set - prev_set
    same = prev_set.intersection(curr_set)

    return decreased, increased, same

# ==============================
# Main Program (Only 5 Scans)
# ==============================
def main():
    print("====================================")
    print("✅ Smart Attendance System Started")
    print(f"📌 System will scan ONLY {MAX_SCANS} times")
    print("Press Q to stop scan window manually")
    print("====================================")

    prev_students = set()

    # ✅ Loop only 5 times
    for scan_number in range(1, MAX_SCANS + 1):

        print(f"\n📸 Scan {scan_number}/{MAX_SCANS}")

        scan_time = datetime.now()

        # Scan classroom
        current_students = scan_classroom(duration_seconds=SCAN_DURATION)

        # Save log
        save_log(current_students, scan_time)

        # Compare changes
        if len(prev_students) > 0:
            dec, inc, same = compare(prev_students, current_students)

            print("\n📌 Attendance Change Report:")
            print("✅ Same Students:", list(same))
            print("❌ Left (Decrease):", list(dec))
            print("➕ Joined (Increase):", list(inc))
        else:
            print("\n📌 First Scan Completed ✅")

        prev_students = current_students

        # Wait before next scan (not after last scan)
        if scan_number < MAX_SCANS:
            print(f"\n⏱ Waiting {SCAN_INTERVAL_SECONDS} seconds for next scan...\n")
            time.sleep(SCAN_INTERVAL_SECONDS)

    print("\n====================================")
    print("✅ Attendance Completed Successfully")
    print("📂 Logs saved in attendance_logs folder")
    print("System stopped after 5 scans")
    print("====================================")

# ==============================
# Run Program
# ==============================
if __name__ == "__main__":
    main()
