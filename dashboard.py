import streamlit as st
import pandas as pd
import os

LOG_FOLDER = "attendance_logs"

st.set_page_config(page_title="Smart Attendance Dashboard", layout="wide")

st.title("📸 Smart Attendance Dashboard (OpenCV)")
st.write("Face Recognition Attendance + Hourly Strength Checking")

if not os.path.exists(LOG_FOLDER):
    st.warning("No attendance logs found.")
    st.stop()

files = [f for f in os.listdir(LOG_FOLDER) if f.endswith(".csv")]

if len(files) == 0:
    st.warning("No logs available. Run attendance_system_opencv.py first.")
    st.stop()

selected_file = st.selectbox("📂 Select Log File", sorted(files, reverse=True))
df = pd.read_csv(os.path.join(LOG_FOLDER, selected_file))

st.subheader("✅ Attendance Records")
st.dataframe(df, use_container_width=True)

col1, col2, col3 = st.columns(3)
col1.metric("Total Entries", len(df))
col2.metric("Unique Students", df["Name"].nunique())
col3.metric("Scans Done", df["Time"].nunique())

st.subheader("🕒 Students Count per Scan Time")
scan_summary = df.groupby("Time")["Name"].nunique().reset_index()
scan_summary.columns = ["Time", "Present Students"]

st.dataframe(scan_summary, use_container_width=True)

st.subheader("📈 Graph")
st.line_chart(scan_summary.set_index("Time"))

