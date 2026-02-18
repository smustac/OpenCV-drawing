import cv2
import mediapipe as mp
import numpy as np
import time


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

canvas = None
prev_x, prev_y = 0, 0


colors = [(0, 255, 0), (0, 0, 255)]
color_index = 0
brush_color = colors[color_index]
brush_thickness = 5


eraser_radius = 80


last_rect_time = 0
rect_cooldown = 5
rectangle_drawn = False
rect_start, rect_end = (0, 0), (0, 0)


last_color_change = 0
color_cooldown = 1


drawing_start_time = 0
drawing_ready = False
drawing_delay = 0.3  


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    if canvas is None:
        canvas = np.zeros_like(frame)

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    current_time = time.time()

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        landmarks = hand.landmark

        finger_tips = [4, 8, 12, 16, 20]
        fingers = []
        for tip in finger_tips[1:]:
            fingers.append(int(landmarks[tip].y < landmarks[tip - 2].y))

        index_x = int(landmarks[8].x * w)
        index_y = int(landmarks[8].y * h)
        thumb_x = int(landmarks[4].x * w)
        thumb_y = int(landmarks[4].y * h)

        thumb_index_dist_x = abs(thumb_x - index_x)
        thumb_up = thumb_index_dist_x > 70
        index_up = fingers[0] == 1

       
        if index_up and thumb_up and (current_time - last_rect_time > rect_cooldown):
            rect_start = (thumb_x, thumb_y)
            rect_end = (index_x, index_y)
            cv2.rectangle(canvas, rect_start, rect_end, (255, 0, 0), 3)
            last_rect_time = current_time
            rectangle_drawn = True
        elif not (index_up and thumb_up):
            rectangle_drawn = False

        if rectangle_drawn:
            cv2.rectangle(canvas, rect_start, rect_end, (255, 0, 0), 3)

        
        if fingers == [1, 1, 0, 0] and (current_time - last_color_change > color_cooldown):
            color_index = (color_index + 1) % len(colors)
            brush_color = colors[color_index]
            last_color_change = current_time

       
        if fingers == [1, 0, 0, 0] and not thumb_up:
            
            if drawing_start_time == 0:
                drawing_start_time = current_time
                drawing_ready = False

           
            if not drawing_ready and (current_time - drawing_start_time >= drawing_delay):
                drawing_ready = True
                prev_x, prev_y = index_x, index_y

            
            if drawing_ready:
                cv2.line(canvas, (prev_x, prev_y), (index_x, index_y), brush_color, brush_thickness)
                prev_x, prev_y = index_x, index_y
        else:
          
            drawing_start_time = 0
            drawing_ready = False
            prev_x, prev_y = 0, 0

        
        if fingers == [1, 1, 1, 1]:  
            hand_x = int(np.mean([lm.x for lm in landmarks]) * w)
            hand_y = int(np.mean([lm.y for lm in landmarks]) * h)
            cv2.circle(canvas, (hand_x, hand_y), eraser_radius, (0, 0, 0), -1)
            cv2.circle(frame, (hand_x, hand_y), eraser_radius, (0, 255, 0), 2)
            prev_x, prev_y = 0, 0

    
    frame = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)
    cv2.imshow("Virtual Paint", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
