from ultralytics import YOLO
import cv2
import cvzone

cap = cv2.VideoCapture("videos/video1.mp4")

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(frame_width, frame_height)

out = cv2.VideoWriter(
    "output.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),fps,(frame_width, frame_height))

model = YOLO("../Yolo-Weights/ppe.pt")
classNames = model.names
myColor= (198, 25, 190)
while True:
    success, img = cap.read()

    if not success:
        break

    # Resize for faster inference
    #img = cv2.resize(img, (WIDTH, HEIGHT))
    results = model(img, conf=0.4)

    # Draw detections
    for r in results:
        for box in r.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            w = x2 - x1
            h = y2 - y1

            #.cornerRect(img, (x1, y1, w, h))

            conf = float(box.conf[0])
            cls = int(box.cls[0])

            label = classNames[cls]
            currentClass= classNames[cls]
            if currentClass == "Hardhat" or currentClass == "Safety Vest":
                myColor = (0, 0, 255)
            else:
                myColor = (255, 255, 0)

            cvzone.putTextRect(
                img,f"{label} {conf:.2f}",(max(0, x1), max(35, y1)),
                scale=1,thickness=1, colorB=myColor, colorT=(255,0,0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color=myColor, thickness=2)

    # Save processed frame
    out.write(img)
    delay = int(1000 / fps)
    cv2.imshow("YOLO Detection", img)

    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Video saved successfully as output.mp4")