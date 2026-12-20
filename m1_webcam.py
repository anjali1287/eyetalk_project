import cv2

# Open the default webcam (index 0)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam. Check if it is connected.")
    exit()

print("Webcam opened successfully. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read frame.")
        break

    # Flip horizontally so it feels like a mirror
    frame = cv2.flip(frame, 1)

    # Show frame dimensions on screen
    h, w = frame.shape[:2]
    cv2.putText(frame, f"Feed OK  {w}x{h}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)

    cv2.imshow("EyeTalk - M1 Webcam Test", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Webcam released. M1 complete.")
