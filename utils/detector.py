from ultralytics import YOLO
import cv2
import os
import time

# ------------------------------------
# MODEL
# ------------------------------------

MODEL_PATH = "models/best.pt"

model = YOLO(MODEL_PATH)


def process_video(input_video, progress_bar=None):

    output_folder = "outputs"
    os.makedirs(output_folder, exist_ok=True)

    output_video = os.path.join(
        output_folder,
        "helmet_detection_output.mp4"
    )

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        raise Exception("Could not open video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # "mp4v" is bundled with OpenCV's ffmpeg backend and needs no external
    # codec DLLs, so it works out of the box on Windows/Linux/Mac.
    # ("avc1"/H.264 gives smoother browser previews but requires an
    # OpenH264 DLL to be installed separately - see note at bottom of file.)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_video,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise Exception(
            "Could not initialize video writer. "
            "Your OpenCV/ffmpeg build may be missing codec support."
        )

    tracked_motorcycles = set()
    tracked_persons = set()
    tracked_helmets = set()
    tracked_nohelmets = set()

    frame_count = 0
    start_time = time.time()

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        if progress_bar is not None and total_frames > 0:
            progress_bar.progress(
                min(int(frame_count / total_frames * 100), 100)
            )

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.35,
            imgsz=640,
            verbose=False
        )

        result = results[0]

        annotated = result.plot(
            line_width=3,
            font_size=1.2
        )


                # ------------------------------------
        # COUNT TRACKED OBJECTS
        # ------------------------------------

        if result.boxes is not None and result.boxes.id is not None:

            ids = result.boxes.id.int().cpu().tolist()
            classes = result.boxes.cls.int().cpu().tolist()

            for track_id, cls in zip(ids, classes):

                class_name = str(model.names[int(cls)]).lower()

                if class_name == "motorcycle":
                    tracked_motorcycles.add(track_id)

                elif class_name == "person":
                    tracked_persons.add(track_id)

                elif class_name == "helmet":
                    tracked_helmets.add(track_id)

                elif class_name == "no_helmet":
                    tracked_nohelmets.add(track_id)

        # ------------------------------------
        # FPS
        # ------------------------------------

        elapsed = time.time() - start_time

        if elapsed > 0:
            current_fps = frame_count / elapsed
        else:
            current_fps = 0

        # ------------------------------------
        # DASHBOARD
        # ------------------------------------

        cv2.rectangle(
            annotated,
            (10, 10),
            (360, 250),
            (35, 35, 35),
            -1
        )

        cv2.putText(
            annotated,
            "Helmet Detection Dashboard",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"Motorcycles : {len(tracked_motorcycles)}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 0, 0),
            2
        )

        cv2.putText(
            annotated,
            f"Persons      : {len(tracked_persons)}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"Helmet       : {len(tracked_helmets)}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated,
            f"No Helmet    : {len(tracked_nohelmets)}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )

        cv2.putText(
            annotated,
            f"Violations   : {len(tracked_nohelmets)}",
            (20, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )

        cv2.putText(
            annotated,
            f"FPS          : {current_fps:.1f}",
            (20, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        # ------------------------------------
        # SAVE FRAME
        # ------------------------------------

        writer.write(annotated)

            # ------------------------------------
    # CLEANUP
    # ------------------------------------

    cap.release()
    writer.release()

    stats = {
        "helmet": len(tracked_helmets),
        "no_helmet": len(tracked_nohelmets),
        "person": len(tracked_persons),
        "motorcycle": len(tracked_motorcycles),
        "violations": len(tracked_nohelmets)
    }

    return output_video, stats