import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load models
face_finder = cv2.dnn.readNet(
    "face_detector/deploy.prototxt",
    "face_detector/res10_300x300_ssd_iter_140000.caffemodel"
)
model = load_model("mask_detector.h5")

# Start camera
camera = cv2.VideoCapture(0)

while True:

    # 1. Capture photo
    captured, photo = camera.read()
    if not captured:
        break

    H, W = photo.shape[:2]

    # 2. Detect faces
    blob = cv2.dnn.blobFromImage(photo, 1.0, (300, 300), (104, 177, 123))
    face_finder.setInput(blob)
    detections = face_finder.forward()[0, 0]

    for confidence, left, top, right, bottom in detections[:, 2:]:

        # 3. Find face coordinates
        if confidence > 0.5:

            x1, y1 = max(0, int(left * W)), max(0, int(top * H))
            x2, y2 = min(W, int(right * W)), min(H, int(bottom * H))

            if x2 > x1 and y2 > y1:

                # 4. Crop face
                face = photo[y1:y2, x1:x2]

                # 5. Prepare face
                face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face = cv2.resize(face, (224, 224)).astype("float32")
                face = np.expand_dims(preprocess_input(face), axis=0)

                # 6. Predict mask
                mask, no_mask = model.predict(face, verbose=0)[0]

                if mask > no_mask:
                    label, color = "Mask", (0, 255, 0)
                else:
                    label, color = "No Mask", (0, 0, 255)

                # 7. Draw rectangle and label
                cv2.rectangle(photo, (x1, y1), (x2, y2), color, 2)
                cv2.putText(photo, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # 8. Display output
    cv2.imshow("Face Mask Detection", photo)
    if cv2.waitKey(1) == ord("q"):
        break

# 9. Close camera
camera.release()
cv2.destroyAllWindows()