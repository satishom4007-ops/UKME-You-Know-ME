import pyautogui
import pygetwindow as gw
import numpy as np
import cv2
import time

# ==============================
# CONFIG
# ==============================
WINDOW_TITLE = "A059"   # change if needed
THRESHOLD_VALUE = 25   # motion sensitivity


# ==============================
# GET WINDOW
# ==============================
windows = gw.getWindowsWithTitle(WINDOW_TITLE)

if len(windows) == 0:
    print("❌ Window not found. Check title.")
    exit()

window = windows[0]
print("✅ Window Found:", window)

prev_gray = None

while True:
    # Get window position
    x, y = window.left, window.top
    w, h = window.width, window.height

    # Capture screen
    screenshot = pyautogui.screenshot(region=(x, y, w, h))

    frame = np.array(screenshot)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    thresh = None  # reset every frame

    # MOTION DETECTION
    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, gray)

        _, thresh = cv2.threshold(diff, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)

        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            if cv2.contourArea(contour) < 500:
                continue

            (cx, cy, cw, ch) = cv2.boundingRect(contour)

            cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), (0, 255, 0), 2)

    prev_gray = gray

    # DISPLAY
    cv2.imshow("📱 Phone Screen", frame)

    if thresh is not None:
        cv2.imshow("⚡ Motion Detection", thresh)

    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()