import cv2
import mediapipe as mp
import numpy as np
import time

# 初始化MediaPipe解决方案
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands

# 引体向上计数参数
pull_up_count = 0
pull_up_stage = None  # "up" or "down"
start_counting = False
start_time = None
time_limit = 60  # 60秒时间限制
success = False


# 计算角度函数
def calculate_angle(a, b, c):
    a = np.array(a)  # First
    b = np.array(b)  # Mid
    c = np.array(c)  # End

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle


# 检测OK手势
def is_ok_gesture(hand_landmarks):
    # 获取关键点坐标
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

    # 计算拇指和食指指尖的距离
    distance = ((thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2) ** 0.5

    # 如果距离小于阈值，认为是OK手势
    return distance < 0.05


# 初始化摄像头
cap = cv2.VideoCapture(0)
hand_connections_drawing_spec = mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2);
pose_connections_drawing_spec = mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)

# min_detection_confidence=0.5：检测到姿势的最低置信度阈值（0.5 表示 50% 的置信度，高于此值才认为检测有效）。
#
# min_tracking_confidence=0.5：跟踪姿势的最低置信度阈值（低于此值会触发重新检测，而不是继续跟踪上一帧的结果）。

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose, mp_hands.Hands(
        min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            continue

        # 转换颜色空间 BGR to RGB
        # BGR 是 OpenCV（cv2）默认的图像存储格式，像素按 蓝(B)、绿(G)、红(R) 的顺序排列。
        # RGB 是大多数其他库（如 Matplotlib、PIL）使用的格式，像素按 红(R)、绿(G)、蓝(B) 的顺序排列。
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # 进行姿势和手势检测
        pose_results = pose.process(image)
        hand_results = hands.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 检测OK手势
        ok_detected = False
        # 检查是否检测到手部
        if hand_results.multi_hand_landmarks:
            # 遍历每一只检测到的手
            for hand_landmarks in hand_results.multi_hand_landmarks:
                # 1. 判断当前手是否是"OK"手势
                if is_ok_gesture(hand_landmarks):
                    ok_detected = True

                # 2. 在图像上绘制手部关键点和骨骼连接线
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=2),
                    hand_connections_drawing_spec)

        # 显示OK手势检测状态
        cv2.putText(image, f'OK Gesture: {"YES" if ok_detected else "NO"}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 如果检测到OK手势且尚未开始计数，则开始计数
        if ok_detected and not start_counting:
            start_counting = True
            start_time = time.time()
            pull_up_count = 0
            success = False
            cv2.putText(image, "START COUNTING PULL-UPS!", (200, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 如果已经开始计数
        if start_counting:
            # 计算剩余时间
            elapsed_time = time.time() - start_time
            remaining_time = max(0, time_limit - elapsed_time)

            # 检查是否超时
            if remaining_time <= 0:
                start_counting = False
                if pull_up_count >= 10:
                    success = True
                else:
                    success = False
                continue

            # 姿势检测和引体向上计数
            try:
                landmarks = pose_results.pose_landmarks.landmark;

                # 获取关键点坐标
                left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                                 landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

                left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                              landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]

                left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                              landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]

                right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                                  landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]

                right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]

                right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

                # 计算肘部角度
                left_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
                right_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
                avg_angle = (left_angle + right_angle) / 2

                # 引体向上计数逻辑
                if avg_angle > 160:
                    pull_up_stage = "down"
                if avg_angle < 60 and pull_up_stage == "down":
                    pull_up_stage = "up"
                    pull_up_count += 1

            except:
                pass

            # 显示计数信息
            cv2.putText(image, f'Pull-ups: {pull_up_count}/10', (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(image, f'Time left: {int(remaining_time)}s', (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 如果完成10个引体向上
            if pull_up_count >= 10:
                success = True
                start_counting = False

        # 显示最终结果
        if not start_counting and (pull_up_count > 0 or success is not None):
            result_text = "SUCCESS!" if success else "FAILED!"
            color = (0, 255, 0) if success else (0, 0, 255)
            cv2.putText(image, result_text, (200, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

        # 绘制姿势关键点
        if pose_results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image,
                pose_results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                pose_connections_drawing_spec)

        cv2.imshow('Pull-up Counter', image)

        # 退出条件
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
