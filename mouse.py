import cv2
import mediapipe as mp
import pyautogui

# Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

# Screen size
screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(0)

# Smooth variables
prev_x, prev_y = 0, 0
smooth_factor = 5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            # 👉 INDEX finger for mouse
            index = hand.landmark[8]

            h, w, _ = frame.shape
            x, y = int(index.x * w), int(index.y * h)

            screen_x = int(index.x * screen_w)
            screen_y = int(index.y * screen_h)

            # 🔥 Smooth movement
            curr_x = prev_x + (screen_x - prev_x) / smooth_factor
            curr_y = prev_y + (screen_y - prev_y) / smooth_factor

            pyautogui.moveTo(curr_x, curr_y)

            prev_x, prev_y = curr_x, curr_y

            # Draw pointer
            cv2.circle(frame, (x, y), 10, (255, 0, 0), -1)

            # 👉 CLICK (pinch)
            thumb = hand.landmark[4]
            index = hand.landmark[8]

            dist = ((thumb.x - index.x)**2 + (thumb.y - index.y)**2)**0.5

            if dist < 0.03:
                pyautogui.click()

    cv2.imshow("Mouse Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()