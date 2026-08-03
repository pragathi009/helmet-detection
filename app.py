import streamlit as st
import os

from utils.detector import process_video

# -------------------------------
# PAGE CONFIG
# -------------------------------

st.set_page_config(
    page_title="Helmet Detection Dashboard",
    page_icon="🪖",
    layout="wide"
)

st.title("🪖 Helmet Detection Dashboard")
st.write("Detect helmets using YOLOv8 + ByteTrack")

st.divider()

uploaded_file = st.file_uploader(
    "Upload Video",
    type=["mp4", "avi", "mov"]
)

if uploaded_file is not None:

    os.makedirs("videos", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    input_path = os.path.join("videos", uploaded_file.name)

    # Save uploaded file
    video_bytes = uploaded_file.getvalue()

    with open(input_path, "wb") as f:
        f.write(video_bytes)

    st.success("✅ Video Uploaded Successfully")

    col1, col2 = st.columns(2)

    # -------------------------------
    # ORIGINAL VIDEO
    # -------------------------------

    with col1:

        st.subheader("Original Video")

        st.video(video_bytes)

    # -------------------------------
    # RUN DETECTION
    # -------------------------------

    if st.button("🚀 Run Detection", use_container_width=True):

        progress = st.progress(0)

        status = st.empty()

        status.info("Running Helmet Detection...")

        output_video, stats = process_video(
            input_path,
            progress
        )

        progress.progress(100)

        status.success("✅ Detection Completed!")

        # -------------------------------
        # SHOW OUTPUT VIDEO
        # -------------------------------

        with col2:

            st.subheader("Processed Video")

            if os.path.exists(output_video):

                with open(output_video, "rb") as file:

                    output_bytes = file.read()

                st.video(output_video)

            else:

                st.error("Processed video not found.")

        st.divider()

        # -------------------------------
        # DASHBOARD
        # -------------------------------

        st.subheader("📊 Detection Statistics")

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("🪖 Helmet", stats["helmet"])
        c2.metric("❌ No Helmet", stats["no_helmet"])
        c3.metric("👤 Persons", stats["person"])
        c4.metric("🏍 Motorcycles", stats["motorcycle"])
        c5.metric("🚨 Violations", stats["violations"])

        st.divider()

        # -------------------------------
        # DOWNLOAD BUTTON
        # -------------------------------

        if os.path.exists(output_video):

            with open(output_video, "rb") as file:

                st.download_button(
                    label="⬇ Download Processed Video",
                    data=file,
                    file_name=os.path.basename(output_video),
                    mime="video/mp4",
                    use_container_width=True
                )

else:

    st.info("👆 Upload a video to begin.")