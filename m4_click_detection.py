import cv2
import numpy as np
import pyautogui
import time

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# ══════════════════════════════════════════════════════════════
#  BLINK DETECTION SETTINGS
# ══════════════════════════════════════════════════════════════
BLINK_CLOSED_FRAMES  = 3    # eyes must be gone for 3+ frames = closed
BLINK_MIN_MS         = 200  # minimum ms for a deliberate blink
BLINK_MAX_MS         = 600  # maximum ms (longer = not a blink, just looking away)

# ══════════════════════════════════════════════════════════════
#  DWELL CLICK SETTINGS
# ══════════════════════════════════════════════════════════════
DWELL_TIME_SEC  = 1.5   # seconds to hold gaze before click fires
DWELL_RADIUS    = 40    # pixels — how much cursor can drift and still count as dwell

# ══════════════════════════════════════════════════════════════
#  STATE VARIABLES
# ══════════════════════════════════════════════════════════════
# Blink state
eyes_closed_frames = 0
blink_start_time   = None
blink_triggered    = False

# Dwell state
dwell_start_time   = None
dwell_anchor_x     = None
dwell_anchor_y     = None
last_click_time    = 0
CLICK_COOLDOWN     = 1.0   # seconds between any two clicks

def get_eye_aspect_ratio(eye_roi_gray):
    """
    Simple eye openness check.
    Returns True if eye appears OPEN, False if CLOSED.
    We check if enough dark pixels (pupil/iris) are found.
    """
    blur = cv2.GaussianBlur(eye_roi_gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY_INV)
    dark_pixels = cv2.countNonZero(thresh)
    total_pixels = eye_roi_gray.shape[0] * eye_roi_gray.shape[1]
    ratio = dark_pixels / total_pixels
    # If more than 8% dark pixels → eye is open
    return ratio > 0.08

def do_click(reason):
    """Fire a left click with cooldown."""
    global last_click_time
    now = time.time()
    if now - last_click_time < CLICK_COOLDOWN:
        return False
    pyautogui.click()
    last_click_time = now
    print(f"CLICK fired! reason={reason}")
    return True

def check_dwell(cursor_x, cursor_y):
    """
    Returns (progress_0_to_1, click_fired).
    Resets anchor if cursor moved too far.
    """
    global dwell_start_time, dwell_anchor_x, dwell_anchor_y

    if dwell_anchor_x is None:
        dwell_anchor_x = cursor_x
        dwell_anchor_y = cursor_y
        dwell_start_time = time.time()
        return 0.0, False

    dist = ((cursor_x - dwell_anchor_x)**2 + (cursor_y - dwell_anchor_y)**2) ** 0.5

    if dist > DWELL_RADIUS:
        # Cursor moved — reset dwell
        dwell_anchor_x = cursor_x
        dwell_anchor_y = cursor_y
        dwell_start_time = time.time()
        return 0.0, False

    elapsed  = time.time() - dwell_start_time
    progress = min(elapsed / DWELL_TIME_SEC, 1.0)

    if progress >= 1.0:
        fired = do_click("DWELL")
        # Reset after click
        dwell_anchor_x = cursor_x
        dwell_anchor_y = cursor_y
        dwell_start_time = time.time()
        return 1.0, fired

    return progress, False

# ── Main loop ─────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("M4 running — test BLINK and DWELL clicks")
print("  Slow blink (200–600ms) = left click")
print("  Hold gaze still 1.5s  = left click")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame  = cv2.flip(frame, 1)
    h, w   = frame.shape[:2]
    gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    now    = time.time()

    eyes_found   = False
    click_label  = ""

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(120, 120))

    if len(faces) > 0:
        (fx, fy, fw, fh) = faces[0]
        cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (255, 255, 0), 1)

        roi_gray  = gray[fy:fy+fh//2, fx:fx+fw]
        roi_color = frame[fy:fy+fh//2, fx:fx+fw]

        eyes = eye_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(30, 30))

        open_count = 0
        for (ex, ey, ew, eh) in eyes[:2]:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 165, 255), 2)
            eye_roi = roi_gray[ey:ey+eh, ex:ex+ew]
            if get_eye_aspect_ratio(eye_roi):
                open_count += 1

        eyes_found = open_count >= 1   # at least 1 eye open

        # ── BLINK DETECTION ───────────────────────────────────
        if not eyes_found:
            # Eyes just closed
            eyes_closed_frames += 1
            if eyes_closed_frames == BLINK_CLOSED_FRAMES:
                blink_start_time  = now
                blink_triggered   = False
        else:
            if eyes_closed_frames >= BLINK_CLOSED_FRAMES and blink_start_time:
                closed_ms = (now - blink_start_time) * 1000
                if BLINK_MIN_MS <= closed_ms <= BLINK_MAX_MS:
                    if do_click("BLINK"):
                        click_label = "BLINK CLICK!"
            eyes_closed_frames = 0
            blink_start_time   = None

        # ── DWELL DETECTION ───────────────────────────────────
        if eyes_found:
            cx, cy     = pyautogui.position()
            progress, fired = check_dwell(cx, cy)

            if fired:
                click_label = "DWELL CLICK!"

            # Draw dwell progress bar at bottom of frame
            bar_w = int(progress * (w - 40))
            cv2.rectangle(frame, (20, h-35), (w-20, h-20), (60, 60, 60), -1)
            if bar_w > 0:
                color = (0, 255, 0) if progress < 0.7 else (0, 200, 255)
                cv2.rectangle(frame, (20, h-35), (20+bar_w, h-20), color, -1)
            pct = int(progress * 100)
            cv2.putText(frame, f"Dwell {pct}%", (20, h-38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    # ── Status display ────────────────────────────────────────
    eye_status = "Eyes: OPEN" if eyes_found else "Eyes: CLOSED"
    eye_color  = (0, 255, 0)  if eyes_found else (0, 0, 255)
    cv2.putText(frame, eye_status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, eye_color, 2)

    if click_label:
        cv2.putText(frame, click_label, (w//2 - 100, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    cv2.putText(frame, "Slow blink=click | Stare still=dwell click | Q=quit",
                (10, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150,150,150), 1)

    cv2.imshow("EyeTalk - M4 Click Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("M4 complete — both click methods working!")
