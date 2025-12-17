from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, Colors
import cv2
import matplotlib.pyplot as plt

# Load YOLO model
model = YOLO("yolov8n.pt")


def draw_boxes(frame, boxes):
    """Draw detected bounding boxes on image frame"""

    # Create annotator object
    annotator = Annotator(frame)

    for box in boxes:
        class_id = box.cls
        class_name = model.names[int(class_id)]
        coordinator = box.xyxy[0]
        confidence = box.conf  

    # Draw bounding box
    if class_id == 15:
        Colors()
        annotator.box_label(box=coordinator,label=class_name,color=(255,0,0)
        )
    return annotator.result() 


def detect_object(frame):
    """Detect object from image frame"""

    # Detect object from image frame
    results = model.predict(frame,verbose=False,)[0]

    for result in results:
        frame = draw_boxes(frame, result.boxes)

    return frame


if __name__ == "__main__":
    video_path = "CatZoomies.mp4"
    cap = cv2.VideoCapture(video_path)
    # Define the codec and create VideoWriter object


    while cap.isOpened():
        # Read image frame
        ret, frame = cap.read()

        if ret:
            # Detect motorcycle from image frame
            frame_result = detect_object(frame)

            # Write result to video
            

            # Show result
            cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
            cv2.putText(frame,"Mr.Nonthaphat Saengurai Clicknext-Internship-2024",(360,50),cv2.FONT_HERSHEY_COMPLEX,1,(0,0,255),2)
            cv2.imshow("Video", frame_result)
            cv2.waitKey(1)

        else:
            break

    # Release the VideoCapture object and close the window
    cap.release()
    cv2.destroyAllWindows()
