import cv2
import mediapipe as mp
import numpy as np
import time

# 初始化MediaPipe解决方案
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands

# 全局参数
pull_up_count = 0
pull_up_stage = None  # "up" or "down"
start_counting = False
start_time = None
time_limit = 80  # 60秒时间限制
success = None
countdown_active = False
countdown_start = None
restart_prompt = False


# 计算角度函数
def calculate_angle(a, b, c):
    a = np.array(a)  # 第一个点
    b = np.array(b)  # 中间点
    c = np.array(c)  # 结束点

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle


# 检测OK手势（优化版）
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
hand_connections_drawing_spec = mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2)
pose_connections_drawing_spec = mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)


# 设置中文字体
def cv2_putText_CN(img, text, pos, color, fontSize):
    # 为了显示中文，我们需要使用支持中文的字体
    # 这里使用PIL库来绘制中文文本
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np

    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)
    # 使用系统字体（需要确保系统有中文字体）
    font = ImageFont.truetype("/Users/yxy/work/python/ai-exercise-demo/font/SimHei.ttf", fontSize, encoding="utf-8")
    draw.text(pos, text, font=font, fill=color)
    img = np.array(img_pil)
    return img


with mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7) as pose, mp_hands.Hands(
        min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            continue

        # 转换颜色空间 BGR to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # 进行姿势和手势检测
        pose_results = pose.process(image)
        hand_results = hands.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 检测OK手势（仅在未开始计数且未显示重新开始提示时）
        ok_detected = False
        if not start_counting and not countdown_active and not restart_prompt:
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    if is_ok_gesture(hand_landmarks):
                        ok_detected = True
                    mp_drawing.draw_landmarks(
                        image,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=2),
                        hand_connections_drawing_spec)

        # 显示OK手势检测状态
        if not start_counting and not countdown_active and not restart_prompt:
            image = cv2_putText_CN(image, f'OK手势: {"检测到" if ok_detected else "未检测到"}',
                                   (10, 30), (0, 255, 0), 20)

        # 如果检测到OK手势且尚未开始计数，则开始倒计时
        if ok_detected and not start_counting and not countdown_active and not restart_prompt:
            countdown_active = True
            countdown_start = time.time()
            pull_up_count = 0
            success = None
            restart_prompt = False

        # 倒计时处理
        if countdown_active:
            elapsed = time.time() - countdown_start
            countdown_num = 3 - int(elapsed)

            if countdown_num > 0:
                # 显示倒计时
                text = f"{countdown_num}"
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 5, 5)[0]
                text_x = (image.shape[1] - text_size[0]) // 2
                text_y = (image.shape[0] + text_size[1]) // 2
                cv2.putText(image, text, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255), 5)
            else:
                # 倒计时结束，开始计数
                countdown_active = False
                start_counting = True
                start_time = time.time()

        # 如果已经开始计数
        if start_counting:
            # 计算剩余时间
            elapsed_time = time.time() - start_time
            remaining_time = max(0, time_limit - elapsed_time)

            # 检查是否超时
            if remaining_time <= 0:
                start_counting = False
                success = pull_up_count >= 10
                restart_prompt = False
                continue

            # 姿势检测和引体向上计数
            try:
                landmarks = pose_results.pose_landmarks.landmark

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

                # 引体向上计数逻辑（优化版）
                # 只有当肩膀和肘部在合理范围内才计数
                shoulder_elbow_dist_left = ((left_shoulder[0] - left_elbow[0]) ** 2 + (
                            left_shoulder[1] - left_elbow[1]) ** 2) ** 0.5
                shoulder_elbow_dist_right = ((right_shoulder[0] - right_elbow[0]) ** 2 + (
                            right_shoulder[1] - right_elbow[1]) ** 2) ** 0.5

                print(f"shoulder_elbow_dist_left: {shoulder_elbow_dist_left}")
                print(f"shoulder_elbow_dist_right: {shoulder_elbow_dist_right}")

                # 合理的距离范围（根据实际调整）
                min_dist = 0.1
                max_dist = 0.4

                if (min_dist < shoulder_elbow_dist_left < max_dist and
                        min_dist < shoulder_elbow_dist_right < max_dist):
                    if avg_angle > 160:
                        pull_up_stage = "down"
                    if avg_angle < 70 and pull_up_stage == "down":  # 调整角度阈值
                        pull_up_stage = "up"
                        pull_up_count += 1
                        print(f"引体向上计数: {pull_up_count}")  # 日志输出

            except Exception as e:
                print(f"姿势检测错误: {e}")  # 日志输出

            # 显示计数信息
            image = cv2_putText_CN(image, f'引体向上: {pull_up_count}/10', (10, 70), (0, 255, 0), 20)
            image = cv2_putText_CN(image, f'剩余时间: {int(remaining_time)}秒', (10, 110), (0, 255, 0), 20)

            # 如果完成10个引体向上
            if pull_up_count >= 10:
                success = True
                start_counting = False
                restart_prompt = True

        # 显示最终结果
        if restart_prompt:
            if success:
                result_text = "挑战成功! 请做出OK手势重新开始"
                color = (0, 255, 0)
            else:
                result_text = "挑战失败! 请做出OK手势重新开始"
                color = (0, 0, 255)

            text_size = cv2.getTextSize(result_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            text_x = (image.shape[1] - text_size[0]) // 2
            image = cv2_putText_CN(image, result_text, (text_x, 100), color, 30)

        # 绘制姿势关键点
        if pose_results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image,
                pose_results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                pose_connections_drawing_spec)

        cv2.imshow('引体向上计数器', image)

        # 退出条件
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
