import cv2
import mediapipe as mp
import joblib
import pyautogui
import time
import os
from collections import deque, Counter
import screen_brightness_control as sbc

# Load model
model = joblib.load("gesture_model_v3.pkl")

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

buffer = deque(maxlen=8)
last_action_time = 0
COOLDOWN = 1.2

# 🔥 Click stability
click_counter = 0
CLICK_THRESHOLD = 5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            # ML prediction
            row = []
            for lm in hand.landmark:
                row.extend([lm.x, lm.y])

            pred = model.predict([row])[0]
            buffer.append(pred)

            if len(buffer) == 8:
                final = Counter(buffer).most_common(1)[0][0]

                # Display gesture
                cv2.putText(frame, f"Gesture: {final}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

                current_time = time.time()

                if current_time - last_action_time > COOLDOWN:

                    if final == "play_pause":
                        pyautogui.press("space")
                        print("Play/Pause")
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
                        print("Screenshot")
                        last_action_time = current_time

                    elif final == "vol_up":
                        pyautogui.press("volumeup")
                        print("Volume Up")
                        last_action_time = current_time

                    elif final == "vol_down":
                        pyautogui.press("volumedown")
                        print("Volume Down")
                        last_action_time = current_time

                    elif final == "bright_up":
                        current = sbc.get_brightness(display=0)[0]
                        sbc.set_brightness(min(100, current + 10))
                        print("Brightness Up")
                        last_action_time = current_time

                    elif final == "bright_down":
                        current = sbc.get_brightness(display=0)[0]
                        sbc.set_brightness(max(0, current - 10))
                        print("Brightness Down")
                        last_action_time = current_time

                    elif final == "zoom_in":
                        pyautogui.hotkey("ctrl", "+")
                        print("Zoom In")
                        last_action_time = current_time

                    elif final == "zoom_out":
                        pyautogui.hotkey("ctrl", "-")
                        print("Zoom Out")
                        last_action_time = current_time

                    elif final == "mute_toggle":
                        pyautogui.press("volumemute")
                        print("Mute Toggle")
                        last_action_time = current_time

                    # 🔥 Stable Click
                    elif final == "click":
                        click_counter += 1

                        if click_counter > CLICK_THRESHOLD:
                            pyautogui.click()
                            print("Click")
                            click_counter = 0
                            last_action_time = current_time
                    else:
                        click_counter = 0

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("AI Gesture System (No Mouse)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()