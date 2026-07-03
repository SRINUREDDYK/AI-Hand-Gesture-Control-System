import cv2
import mediapipe as mp
import joblib
import pyautogui
import time
import os
from collections import deque, Counter

# Load model
model = joblib.load("gesture_model.pkl")

# Mediapipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Screenshot folder
folder = "SSS"
os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0)

# Stability buffer
buffer = deque(maxlen=8)

# Cooldown
last_action_time = 0
COOLDOWN = 1.2

# 🔥 STATE VARIABLE (IMPORTANT)
is_paused = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            row = []
            for lm in hand.landmark:
                row.extend([lm.x, lm.y])

            pred = model.predict([row])[0]

            # Add to buffer
            buffer.append(pred)

            if len(buffer) == 8:
                final = Counter(buffer).most_common(1)[0][0]

                cv2.putText(frame, f"Gesture: {final}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

                current_time = time.time()

                if current_time - last_action_time > COOLDOWN:

                    # 🔥 FIXED PAUSE/RUN
                    if final == "pause" and not is_paused:
                        pyautogui.press("space")
                        print("Paused")
                        is_paused = True
                        last_action_time = current_time

                    elif final == "run" and is_paused:
                        pyautogui.press("space")
                        print("Running")
                        is_paused = False
                        last_action_time = current_time

                    elif final == "next":
                        pyautogui.hotkey("ctrl", "tab")
                        print("Next Tab")
                        last_action_time = current_time

                    elif final == "prev":
                        pyautogui.hotkey("ctrl", "shift", "tab")
                        print("Previous Tab")
                        last_action_time = current_time

                    elif final == "screenshot":
                        filename = os.path.join(folder, f"screenshot_{int(current_time)}.png")
                        pyautogui.screenshot(filename)
                        print("Screenshot saved")
                        last_action_time = current_time

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("AI Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()