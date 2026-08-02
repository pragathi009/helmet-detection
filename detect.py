from ultralytics import YOLO
import cv2
import os

model = YOLO("models/best.pt")
print(model.names)

video = "videos/test.mp4"
cap = cv2.VideoCapture(video)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

os.makedirs("outputs", exist_ok=True)

writer = cv2.VideoWriter(
    "outputs/tracked_output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

cv2.namedWindow("Helmet Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Helmet Detection", 1000, 600)

tracked_motorcycles = set()
tracked_persons = set()
tracked_helmets = set()
tracked_nohelmets = set()
tracked_caps = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.35,
        verbose=False
    )

    result = results[0]
    annotated = result.plot(
        font_size=2,
        line_width=4
    )

    if result.boxes is not None and result.boxes.id is not None:
        ids = result.boxes.id.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()

        for track_id, cls in zip(ids, classes):
            class_name = str(model.names[int(cls)]).strip().lower()

            if class_name == "motorcycle":
                tracked_motorcycles.add(track_id)
            elif class_name == "person":
                tracked_persons.add(track_id)
            elif class_name == "helmet":
                tracked_helmets.add(track_id)
            elif class_name == "cap":
                tracked_caps.add(track_id)
            elif class_name == "no_helmet":
                tracked_nohelmets.add(track_id)

    cv2.putText(annotated, f"Motorcycles : {len(tracked_motorcycles)}",
                (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,0,0), 2)
    cv2.putText(annotated, f"Persons : {len(tracked_persons)}",
                (20,75), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,255), 2)
    cv2.putText(annotated, f"Helmet : {len(tracked_helmets)}",
                (20,110), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 2)
    cv2.putText(annotated, f"No Helmet : {len(tracked_nohelmets)}",
                (20,145), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 2)
    cv2.putText(annotated, f"Cap : {len(tracked_caps)}",
                (20,180), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,0), 2)

    writer.write(annotated)
    display = cv2.resize(annotated, (1000,600))
    cv2.imshow("Helmet Detection", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == 27:
        break

cap.release()
writer.release()
cv2.destroyAllWindows()