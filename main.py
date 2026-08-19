import cv2
import mediapipe as mp
import math
import pyautogui
import time

# -----------------------------------
# MediaPipe setup
# -----------------------------------
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# -----------------------------------
# Camera
# -----------------------------------
cap = cv2.VideoCapture(0)

# -----------------------------------
# Screen size
# -----------------------------------
screen_width, screen_height = pyautogui.size()

# -----------------------------------
# Smooth mouse movement
# -----------------------------------
smooth_factor = 0.25

previous_x = 0
previous_y = 0

# -----------------------------------
# Control area
# -----------------------------------
frame_reduction = 100

# -----------------------------------
# Click settings
# -----------------------------------
last_left_click = 0
last_right_click = 0

click_cooldown = 0.8

# -----------------------------------
# Scroll settings
# -----------------------------------
previous_middle_y = None
scroll_threshold = 0.03

# -----------------------------------
# Main loop
# -----------------------------------
while True:

    success, frame = cap.read()

    if not success:
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    frame_height, frame_width, _ = frame.shape

    # -----------------------------------
    # Control rectangle
    # -----------------------------------
    cv2.rectangle(
        frame,
        (frame_reduction, frame_reduction),
        (
            frame_width - frame_reduction,
            frame_height - frame_reduction
        ),
        (255, 0, 0),
        2
    )

    # -----------------------------------
    # Convert BGR → RGB
    # -----------------------------------
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    # -----------------------------------
    # Hand detected
    # -----------------------------------
    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # -----------------------------------
            # Landmarks
            # -----------------------------------
            thumb = hand_landmarks.landmark[4]
            index = hand_landmarks.landmark[8]
            middle = hand_landmarks.landmark[12]

            # -----------------------------------
            # Index finger position
            # -----------------------------------
            x = int(index.x * frame_width)
            y = int(index.y * frame_height)

            # -----------------------------------
            # Mouse coordinates
            # -----------------------------------
            mouse_x = int(
                (x - frame_reduction)
                * screen_width
                / (frame_width - 2 * frame_reduction)
            )

            mouse_y = int(
                (y - frame_reduction)
                * screen_height
                / (frame_height - 2 * frame_reduction)
            )

            # Keep cursor inside screen
            mouse_x = max(
                0,
                min(screen_width - 1, mouse_x)
            )

            mouse_y = max(
                0,
                min(screen_height - 1, mouse_y)
            )

            # -----------------------------------
            # Smooth cursor movement
            # -----------------------------------
            current_x = previous_x + (
                mouse_x - previous_x
            ) * smooth_factor

            current_y = previous_y + (
                mouse_y - previous_y
            ) * smooth_factor

            pyautogui.moveTo(
                int(current_x),
                int(current_y)
            )

            previous_x = current_x
            previous_y = current_y

            # -----------------------------------
            # Calculate distances
            # -----------------------------------
            left_distance = math.sqrt(
                (thumb.x - index.x) ** 2 +
                (thumb.y - index.y) ** 2
            )

            right_distance = math.sqrt(
                (thumb.x - middle.x) ** 2 +
                (thumb.y - middle.y) ** 2
            )

            # -----------------------------------
            # Draw landmarks
            # -----------------------------------
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # -----------------------------------
            # LEFT CLICK
            # -----------------------------------
            if left_distance < 0.05:

                cv2.putText(
                    frame,
                    "LEFT CLICK",
                    (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

                current_time = time.time()

                if (
                    current_time - last_left_click
                    > click_cooldown
                ):

                    pyautogui.click(button="left")

                    last_left_click = current_time

                    print("LEFT CLICK")

            # -----------------------------------
            # RIGHT CLICK
            # -----------------------------------
            elif right_distance < 0.05:

                cv2.putText(
                    frame,
                    "RIGHT CLICK",
                    (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 0),
                    2
                )

                current_time = time.time()

                if (
                    current_time - last_right_click
                    > click_cooldown
                ):

                    pyautogui.click(button="right")

                    last_right_click = current_time

                    print("RIGHT CLICK")

            # -----------------------------------
            # SCROLL
            # -----------------------------------

            middle_y = middle.y

            if previous_middle_y is not None:

                movement = previous_middle_y - middle_y

                if abs(movement) > scroll_threshold:

                    if movement > 0:

                        pyautogui.scroll(3)

                        cv2.putText(
                            frame,
                            "SCROLL UP",
                            (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2
                        )

                        print("SCROLL UP")

                    else:

                        pyautogui.scroll(-3)

                        cv2.putText(
                            frame,
                            "SCROLL DOWN",
                            (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2
                        )

                        print("SCROLL DOWN")

            previous_middle_y = middle_y

            # -----------------------------------
            # Display distances
            # -----------------------------------

            cv2.putText(
                frame,
                f"Index: {left_distance:.3f}",
                (10, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Middle: {right_distance:.3f}",
                (10, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    else:
        # Reset scrolling when hand disappears
        previous_middle_y = None

    # -----------------------------------
    # Display
    # -----------------------------------
    cv2.imshow(
        "Vertical Mouse Control",
        frame
    )

    # -----------------------------------
    # Quit
    # -----------------------------------
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------------
# Cleanup
# -----------------------------------
cap.release()
cv2.destroyAllWindows()