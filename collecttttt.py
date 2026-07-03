import cv2
import mediapipe as mp
import csv
import os

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# 🔥 ALL NEW GESTURES
gestures = [
    "play_pause",
    "next",
    "prev",
    "screenshot",
    "vol_up",
    "vol_down",
    "bright_up",
    "bright_down",
    "zoom_in",
    "zoom_out",
    "click",
    "mute_toggle"
]

gesture_index = 0

cap = cv2.VideoCapture(0)

data = []
collecting = False
sample_count = 0
MAX_SAMPLES = 200

print("Controls:")
print("Press S → Start collecting")
print("Press N → Next gesture")
print("Press Q → Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    current_label = gestures[gesture_index]

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            if collecting:
                row = []
                for lm in hand.landmark:
                    row.extend([lm.x, lm.y])

                row.append(current_label)
                data.append(row)
                sample_count += 1

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # Display info
    cv2.putText(frame, f"Gesture: {current_label}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Samples: {sample_count}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.putText(frame, "S: Start | N: Next | Q: Quit", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.imshow("Data Collection V2", frame)

    key = cv2.waitKey(1) & 0xFF

    # Start collecting
    if key == ord('s'):
        collecting = True
        sample_count = 0
        print(f"Collecting for {current_label}...")

    # Auto stop
    if sample_count >= MAX_SAMPLES:
        collecting = False
        print(f"{current_label} done!")

    # Next gesture
    if key == ord('n'):
        collecting = False
        sample_count = 0
        gesture_index = (gesture_index + 1) % len(gestures)
        print(f"Switched to {gestures[gesture_index]}")

    # Quit
    if key == ord('q'):
        break

# 🔥 SAVE TO NEW DATASET
file_exists = os.path.isfile("dataset_v2.csv")

with open("dataset_v2.csv", "a", newline="") as f:
    writer = csv.writer(f)

    # optional header (only first time)
    if not file_exists:
        pass

    writer.writerows(data)

cap.release()
cv2.destroyAllWindows()

print("✅ New dataset saved as dataset_v2.csv")