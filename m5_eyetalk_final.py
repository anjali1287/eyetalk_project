import cv2
import numpy as np
import pyautogui
import time

# ══════════════════════════════════════════════════════════════
#   EyeTalk — Full Eye-Controlled Cursor System
#   M2 Eye Detection + M3 Gaze Cursor + M4 Blink + Dwell Click
# ══════════════════════════════════════════════════════════════

pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

SCREEN_W, SCREEN_H = pyautogui.size()

# ── Settings ──────────────────────────────────────────────────
SPEED         = 18
LEFT_THRESH   = 0.40
RIGHT_THRESH  = 0.60
UP_THRESH     = 0.42
DOWN_THRESH   = 0.56
SMOOTH_FRAMES = 5
BLINK_MIN_MS  = 200
BLINK_MAX_MS  = 600
BLINK_FRAMES  = 3
DWELL_TIME    = 1.5
DWELL_RADIUS  = 40
CLICK_COOLDOWN= 1.0

# ── State ─────────────────────────────────────────────────────
gaze_history       = []
eyes_closed_frames = 0
blink_start_time   = None
dwell_start_time   = None
dwell_anchor_x     = None
dwell_anchor_y     = None
last_click_time    = 0
click_flash        = ""
click_flash_timer  = 0

# ── Helpers ───────────────────────────────────────────────────
def get_pupil_pos(eye_gray, ew, eh):
    blur = cv2.GaussianBlur(eye_gray, (7,7), 0)
    _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    pupil = max(contours, key=cv2.contourArea)
    M = cv2.moments(pupil)
    if M['m00'] == 0:
        return None
    return int(M['m10']/M['m00'])/ew, int(M['m01']/M['m00'])/eh

def eye_is_open(eye_gray):
    blur = cv2.GaussianBlur(eye_gray, (7,7), 0)
    _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY_INV)
    ratio = cv2.countNonZero(thresh) / (eye_gray.shape[0] * eye_gray.shape[1])
    return ratio > 0.08

def smooth(rx, ry):
    gaze_history.append((rx, ry))
    if len(gaze_history) > SMOOTH_FRAMES:
        gaze_history.pop(0)
    ax = sum(g[0] for g in gaze_history) / len(gaze_history)
    ay = sum(g[1] for g in gaze_history) / len(gaze_history)
    return ax, ay

def get_direction(rx, ry):
    if   rx < LEFT_THRESH:  return "LEFT"
    elif rx > RIGHT_THRESH: return "RIGHT"
    elif ry < UP_THRESH:    return "UP"
    elif ry > DOWN_THRESH:  return "DOWN"
    else:                   return "CENTRE"

def move_cursor(direction):
    cx, cy = pyautogui.position()
    if   direction == "LEFT":  pyautogui.moveTo(max(0, cx-SPEED), cy, duration=0)
    elif direction == "RIGHT": pyautogui.moveTo(min(SCREEN_W, cx+SPEED), cy, duration=0)
    elif direction == "UP":    pyautogui.moveTo(cx, max(0, cy-SPEED), duration=0)
    elif direction == "DOWN":  pyautogui.moveTo(cx, min(SCREEN_H, cy+SPEED), duration=0)

def do_click(reason):
    global last_click_time, click_flash, click_flash_timer
    if time.time() - last_click_time < CLICK_COOLDOWN:
        return False
    pyautogui.click()
    last_click_time   = time.time()
    click_flash       = "BLINK CLICK!" if reason == "BLINK" else "DWELL CLICK!"
    click_flash_timer = time.time()
    print(f"CLICK fired: {reason}")
    return True

def check_dwell():
    global dwell_start_time, dwell_anchor_x, dwell_anchor_y
    cx, cy = pyautogui.position()
    if dwell_anchor_x is None:
        dwell_anchor_x, dwell_anchor_y, dwell_start_time = cx, cy, time.time()
        return 0.0
    dist = ((cx-dwell_anchor_x)**2 + (cy-dwell_anchor_y)**2) ** 0.5
    if dist > DWELL_RADIUS:
        dwell_anchor_x, dwell_anchor_y, dwell_start_time = cx, cy, time.time()
        return 0.0
    progress = min((time.time()-dwell_start_time) / DWELL_TIME, 1.0)
    if progress >= 1.0:
        do_click("DWELL")
        dwell_anchor_x, dwell_anchor_y, dwell_start_time = cx, cy, time.time()
        return 1.0
    return progress

# ── Main loop ─────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("=" * 50)
print("  EyeTalk — Full System Running")
print("  Look LEFT/RIGHT/UP/DOWN  = move cursor")
print("  Slow blink (200-600ms)   = click")
print("  Stare still for 1.5s     = dwell click")
print("  Move mouse to TOP-LEFT   = emergency stop")
print("  Press Q                  = quit")
print("=" * 50)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    now   = time.time()

    direction  = "CENTRE"
    eyes_open  = False
    dwell_prog = 0.0

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(120,120))

    if len(faces) == 0:
        cv2.putText(frame, "No face detected — move closer", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    else:
        (fx,fy,fw,fh) = faces[0]
        cv2.rectangle(frame, (fx,fy), (fx+fw,fy+fh), (255,255,0), 1)

        roi_gray  = gray[fy:fy+fh//2, fx:fx+fw]
        roi_color = frame[fy:fy+fh//2, fx:fx+fw]

        eyes = eye_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(30,30))

        open_count = 0
        all_pos    = []

        for (ex,ey,ew,eh) in eyes[:2]:
            cv2.rectangle(roi_color, (ex,ey), (ex+ew,ey+eh), (0,165,255), 2)
            eye_gray = roi_gray[ey:ey+eh, ex:ex+ew]

            if eye_is_open(eye_gray):
                open_count += 1
                pos = get_pupil_pos(eye_gray, ew, eh)
                if pos:
                    all_pos.append(pos)
                    cv2.circle(roi_color,
                               (ex+int(pos[0]*ew), ey+int(pos[1]*eh)),
                               4, (255,0,255), -1)

        eyes_open = open_count >= 1

        # Gaze → cursor
        if all_pos:
            rx = sum(p[0] for p in all_pos) / len(all_pos)
            ry = sum(p[1] for p in all_pos) / len(all_pos)
            rx, ry    = smooth(rx, ry)
            direction = get_direction(rx, ry)
            move_cursor(direction)
            cv2.putText(frame, f"x:{rx:.2f}  y:{ry:.2f}", (20,70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

        # Blink detection
        if not eyes_open:
            eyes_closed_frames += 1
            if eyes_closed_frames == BLINK_FRAMES:
                blink_start_time = now
        else:
            if eyes_closed_frames >= BLINK_FRAMES and blink_start_time:
                ms = (now - blink_start_time) * 1000
                if BLINK_MIN_MS <= ms <= BLINK_MAX_MS:
                    do_click("BLINK")
            eyes_closed_frames = 0
            blink_start_time   = None

        # Dwell detection
        if eyes_open:
            dwell_prog = check_dwell()

    # ── HUD display ───────────────────────────────────────────
    dcol = (0,165,255) if direction in ("LEFT","RIGHT") else \
           (0,255,0)   if direction in ("UP","DOWN")    else (200,200,200)
    cv2.putText(frame, f"GAZE: {direction}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, dcol, 2)

    mx, my = w//2, h//2
    arrows = {
        "LEFT":  ((mx,my),(mx-40,my)),
        "RIGHT": ((mx,my),(mx+40,my)),
        "UP":    ((mx,my),(mx,my-40)),
        "DOWN":  ((mx,my),(mx,my+40)),
    }
    if direction in arrows:
        cv2.arrowedLine(frame, arrows[direction][0], arrows[direction][1],
                        dcol, 3, tipLength=0.4)

    # Dwell progress bar
    bar_w = int(dwell_prog * (w-40))
    cv2.rectangle(frame, (20,h-35), (w-20,h-20), (60,60,60), -1)
    if bar_w > 0:
        bc = (0,255,0) if dwell_prog < 0.7 else (0,200,255)
        cv2.rectangle(frame, (20,h-35), (20+bar_w,h-20), bc, -1)
    cv2.putText(frame, f"Dwell {int(dwell_prog*100)}%", (20,h-38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    # Click flash
    if click_flash and now - click_flash_timer < 0.8:
        cv2.putText(frame, click_flash, (w//2-120, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 3)
    else:
        click_flash = ""

    # Eye open/closed status
    estatus = "Eyes: OPEN" if eyes_open else "Eyes: CLOSED"
    ecol    = (0,255,0)    if eyes_open else (0,0,255)
    cv2.putText(frame, estatus, (w-165,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, ecol, 2)

    cv2.putText(frame, "Q=quit  |  TOP-LEFT corner = emergency stop",
                (10,h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120,120,120), 1)

    cv2.imshow("EyeTalk — Full System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("EyeTalk session ended. Well done!")
