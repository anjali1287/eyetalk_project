import cv2
import numpy as np
import pyautogui
import time

# ── Safety: disable pyautogui fail-safe corner ───────────────
pyautogui.FAILSAFE = True   # move mouse to TOP-LEFT corner to emergency stop
pyautogui.PAUSE = 0         # no delay between commands

# ── Load OpenCV detectors ─────────────────────────────────────
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# ── Screen size ───────────────────────────────────────────────
SCREEN_W, SCREEN_H = pyautogui.size()

# ── Cursor movement speed (pixels per frame) ──────────────────
SPEED = 18

# ── Gaze thresholds (tune these if detection feels off) ───────
# rel_x: 0.0 = far left edge of eye box, 1.0 = far right
# rel_y: 0.0 = top of eye box,           1.0 = bottom
LEFT_THRESH   = 0.38   # pupil left  of this  → look left
RIGHT_THRESH  = 0.62   # pupil right of this  → look right
UP_THRESH     = 0.38   # pupil above this     → look up
DOWN_THRESH   = 0.62   # pupil below this     → look down

# ── Smoothing buffer ──────────────────────────────────────────
gaze_history = []
SMOOTH_FRAMES = 5   # average over last 5 frames

def get_pupil_position(eye_roi_gray, ew, eh):
    """Returns (rel_x, rel_y) of pupil centre, or None if not found."""
    blur = cv2.GaussianBlur(eye_roi_gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    pupil = max(contours, key=cv2.contourArea)
    M = cv2.moments(pupil)
    if M['m00'] == 0:
        return None
    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])
    return cx / ew, cy / eh   # normalised 0.0–1.0

def smooth_gaze(rel_x, rel_y):
    """Average last N frames to reduce jitter."""
    gaze_history.append((rel_x, rel_y))
    if len(gaze_history) > SMOOTH_FRAMES:
        gaze_history.pop(0)
    avg_x = sum(g[0] for g in gaze_history) / len(gaze_history)
    avg_y = sum(g[1] for g in gaze_history) / len(gaze_history)
    return avg_x, avg_y

def get_direction(rel_x, rel_y):
    """Convert normalised pupil position to gaze direction label."""
    if rel_x < LEFT_THRESH:
        return "LEFT"
    elif rel_x > RIGHT_THRESH:
        return "RIGHT"
    elif rel_y < UP_THRESH:
        return "UP"
    elif rel_y > DOWN_THRESH:
        return "DOWN"
    else:
        return "CENTRE"

def move_cursor(direction):
    """Move cursor based on gaze direction."""
    cx, cy = pyautogui.position()
    if direction == "LEFT":
        pyautogui.moveTo(max(0, cx - SPEED), cy, duration=0)
    elif direction == "RIGHT":
        pyautogui.moveTo(min(SCREEN_W, cx + SPEED), cy, duration=0)
    elif direction == "UP":
        pyautogui.moveTo(cx, max(0, cy - SPEED), duration=0)
    elif direction == "DOWN":
        pyautogui.moveTo(cx, min(SCREEN_H, cy + SPEED), duration=0)
    # CENTRE → no movement

# ── Direction display colours ─────────────────────────────────
DIR_COLORS = {
    "LEFT":   (0, 165, 255),   # orange
    "RIGHT":  (0, 165, 255),
    "UP":     (0, 255, 0),     # green
    "DOWN":   (0, 255, 0),
    "CENTRE": (200, 200, 200), # grey
}

# ── Main loop ─────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("M3 running — move your eyes to move the cursor!")
print("EMERGENCY STOP: move mouse to TOP-LEFT corner of screen")
print("Press Q in the window to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    direction = "CENTRE"

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(120, 120))

    if len(faces) == 0:
        cv2.putText(frame, "No face — move closer", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        (fx, fy, fw, fh) = faces[0]   # use first detected face
        cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (255, 255, 0), 1)

        roi_gray  = gray[fy:fy+fh//2, fx:fx+fw]
        roi_color = frame[fy:fy+fh//2, fx:fx+fw]

        eyes = eye_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(30, 30))

        eye_count = 0
        all_rel = []

        for (ex, ey, ew, eh) in eyes:
            if eye_count >= 2:
                break
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 165, 255), 2)

            eye_roi = roi_gray[ey:ey+eh, ex:ex+ew]
            pos = get_pupil_position(eye_roi, ew, eh)

            if pos:
                rel_x, rel_y = pos
                all_rel.append((rel_x, rel_y))
                # Draw pupil dot
                px = ex + int(rel_x * ew)
                py = ey + int(rel_y * eh)
                cv2.circle(roi_color, (px, py), 4, (255, 0, 255), -1)

            eye_count += 1

        # Average both eyes if detected
        if all_rel:
            avg_rx = sum(r[0] for r in all_rel) / len(all_rel)
            avg_ry = sum(r[1] for r in all_rel) / len(all_rel)
            avg_rx, avg_ry = smooth_gaze(avg_rx, avg_ry)
            direction = get_direction(avg_rx, avg_ry)
            move_cursor(direction)

            # Show pupil ratio
            cv2.putText(frame, f"Pupil x:{avg_rx:.2f}  y:{avg_ry:.2f}",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # ── Direction indicator (big text) ───────────────────────
    color = DIR_COLORS.get(direction, (255, 255, 255))
    cv2.putText(frame, f"GAZE: {direction}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # ── Arrow overlay ─────────────────────────────────────────
    cx_frame, cy_frame = w//2, h//2
    arrows = {
        "LEFT":  ((cx_frame, cy_frame), (cx_frame-40, cy_frame)),
        "RIGHT": ((cx_frame, cy_frame), (cx_frame+40, cy_frame)),
        "UP":    ((cx_frame, cy_frame), (cx_frame, cy_frame-40)),
        "DOWN":  ((cx_frame, cy_frame), (cx_frame, cy_frame+40)),
    }
    if direction in arrows:
        cv2.arrowedLine(frame, arrows[direction][0], arrows[direction][1],
                        color, 3, tipLength=0.4)

    cv2.putText(frame, "Q=quit | TOP-LEFT corner = emergency stop",
                (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150,150,150), 1)

    cv2.imshow("EyeTalk - M3 Gaze Cursor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("M3 complete — cursor control working!")
