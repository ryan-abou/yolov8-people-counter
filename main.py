# pip install ultralytics opencv-python

"""
======================================================
  People Detection & Counter — Images Only (YOLOv8)
======================================================


Detects and counts people in a single image file.
Draws a bounding box around each person and overlays
the total count. No video, no webcam, no tracking.


Requirements:
    pip install ultralytics opencv-python


Usage:
    python main.py <image_path>


Example:
    python main.py crowd.jpg


The annotated result is saved as 'output.jpg' and
shown in a window (press any key to close).
"""


import sys
import cv2
from ultralytics import YOLO


# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────


MODEL_NAME        = "yolov8n.pt"  # Nano model: fast and small (~6 MB download)
CONFIDENCE_THRESH = 0.40          # Ignore detections below this confidence level
PERSON_CLASS_ID   = 0             # COCO class 0 = "person"


BOX_COLOR  = (0, 200, 0)      # Green bounding boxes (BGR)
TEXT_COLOR = (255, 255, 255)  # White text



# ──────────────────────────────────────────────────────────────
# STEP 1 — Load the pre-trained YOLOv8 model
# ──────────────────────────────────────────────────────────────


def load_model(model_name: str) -> YOLO:
    """
    Load YOLOv8 weights by name.
    Ultralytics auto-downloads the file on first use, then caches it.
    """
    print(f"[INFO] Loading model: {model_name} …")
    model = YOLO(model_name)
    print("[INFO] Model ready.")
    return model


# ──────────────────────────────────────────────────────────────
# STEP 2 — Read the image from disk
# ──────────────────────────────────────────────────────────────


def load_image(image_path: str):
    """
    Read an image file into a NumPy array (BGR format).
    Exits with an error message if the file cannot be opened.
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Could not read image: '{image_path}'")
        print("        Check that the file exists and is a valid image.")
        sys.exit(1)
    return frame




# ──────────────────────────────────────────────────────────────
# STEP 3 — Run inference and filter for people
# ──────────────────────────────────────────────────────────────


def detect_people(frame, model: YOLO):
    """
    Run the model on the image and return only 'person' detections
    that meet the confidence threshold.


    Returns a list of tuples: (x1, y1, x2, y2, confidence)
    """
    # Run YOLOv8 on the image; verbose=False silences per-image console spam
    results = model(frame, verbose=False)


    # results is a list — one entry per image passed in; we sent one image
    detections = results[0]


    people = []
    for box in detections.boxes:
        class_id   = int(box.cls[0])
        confidence = float(box.conf[0])


        # Keep only person detections above our confidence threshold
        if class_id == PERSON_CLASS_ID and confidence >= CONFIDENCE_THRESH:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            people.append((x1, y1, x2, y2, confidence))


    return people




# ──────────────────────────────────────────────────────────────
# STEP 4 — Draw bounding boxes and the people count
# ──────────────────────────────────────────────────────────────


def annotate_image(frame, people: list):
    """
    Draw a box around each detected person and overlay the total count.
    Returns the annotated image (modifies in place).
    """
    font = cv2.FONT_HERSHEY_SIMPLEX


    # Draw a box + confidence label for every detected person
    for (x1, y1, x2, y2, confidence) in people:
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)


        label = f"Person {confidence:.0%}"
        cv2.putText(frame, label, (x1, max(y1 - 8, 0)),
                    font, 0.55, BOX_COLOR, 2)


    # Overlay the total count in the top-left corner
    count_text = f"People detected: {len(people)}"
    cv2.rectangle(frame, (0, 0), (280, 38), (0, 0, 0), -1)  # dark background
    cv2.putText(frame, count_text, (8, 26), font, 0.8, TEXT_COLOR, 2)


    return frame




# ──────────────────────────────────────────────────────────────
# STEP 5 — Save and display the result
# ──────────────────────────────────────────────────────────────


def show_and_save(frame, output_path: str = "output.jpg") -> None:
    """
    Save the annotated image to disk and open it in a window.
    Press any key to close the window.
    """
    cv2.imwrite(output_path, frame)
    print(f"[INFO] Saved annotated image → '{output_path}'")


    cv2.imshow("People Counter — press any key to close", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()




# ──────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(0)


    image_path = sys.argv[1]


    # Pipeline: load model → read image → detect → annotate → display
    model  = load_model(MODEL_NAME)
    frame  = load_image(image_path)
    people = detect_people(frame, model)
    frame  = annotate_image(frame, people)


    print(f"[RESULT] People detected: {len(people)}")
    show_and_save(frame)




if __name__ == "__main__":
    main()
