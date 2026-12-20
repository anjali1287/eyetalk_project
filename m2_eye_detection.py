import cv2
import numpy as np

# ── Load OpenCV built-in detectors ───────────────────────────
# These come FREE with opencv-python, no extra download needed
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# ── Webcam setup ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("M2 running (OpenCV only - no MediaPipe needed)")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ── Detect face ──────────────────────────────────────────
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(120, 120))

    if len(faces) == 0:
        cv2.putText(frame, "No face detected - move closer", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        for (fx, fy, fw, fh) in faces:
            # Draw face rectangle
            cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (255, 255, 0), 1)

            # Only look for eyes in the TOP HALF of the face
            roi_gray  = gray[fy:fy+fh//2, fx:fx+fw]
            roi_color = frame[fy:fy+fh//2, fx:fx+fw]

            eyes = eye_cascade.detectMultiScale(
                roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(30, 30))

            eye_count = 0
            for (ex, ey, ew, eh) in eyes:
                if eye_count >= 2:
                    break

                # Draw eye rectangle (orange)
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 165, 255), 2)

                # Find pupil inside eye region using dark pixel detection
                eye_roi = roi_gray[ey:ey+eh, ex:ex+ew]
                eye_roi_blur = cv2.GaussianBlur(eye_roi, (7, 7), 0)

                # Pupil is the darkest region
                _, thresh = cv2.threshold(eye_roi_blur, 50, 255, cv2.THRESH_BINARY_INV)
                contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    pupil = max(contours, key=cv2.contourArea)
                    M = cv2.moments(pupil)
                    if M['m00'] != 0:
                        cx = int(M['m10'] / M['m00'])
                        cy = int(M['m01'] / M['m00'])
                        # Draw pupil centre (magenta dot)
                        cv2.circle(roi_color, (ex+cx, ey+cy), 4, (255, 0, 255), -1)

                        rel_x = cx / ew
                        rel_y = cy / eh

                        label = f"eye{eye_count+1} x:{rel_x:.2f} y:{rel_y:.2f}"
                        cv2.putText(frame, label,
                                    (fx + ex, fy + ey - 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 255), 1)

                eye_count += 1

            status = f"Face found | Eyes: {min(len(eyes),2)}"
            cv2.putText(frame, status, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    cv2.putText(frame, "Press Q to quit", (20, frame.shape[0]-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.imshow("EyeTalk - M2 Eye Detection (OpenCV)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("M2 complete - ready for M3!")
