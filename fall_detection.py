import cv2
import numpy as np
from ultralytics import YOLO
import time

# COCO keypoint skeleton lines
SKELETON = [
    (5, 7), (7, 9),       # left arm
    (6, 8), (8, 10),      # right arm
    (11, 13), (13, 15),   # left leg
    (12, 14), (14, 16),   # right leg
    (5, 6),               # shoulders
    (11, 12),             # hips
    (5, 11), (6, 12)      # torso
]


def draw_skeleton(frame, kpts):
    """Draw body skeleton on frame."""
    for (a, b) in SKELETON:
        try:
            x1, y1 = kpts[a]
            x2, y2 = kpts[b]
            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
        except:
            continue


def is_fall(keypoints):
    """
    Simple fall detection heuristics.
    """
    if keypoints is None or len(keypoints) < 17:
        return False

    head_y = keypoints[0][1]
    hip_y = (keypoints[11][1] + keypoints[12][1]) / 2
    xs = [p[0] for p in keypoints]
    ys = [p[1] for p in keypoints]
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)

    horizontal = w > h * 1.2
    head_low = head_y > hip_y - 30

    return horizontal and head_low


def main():

    model = YOLO("yolov8n-pose.pt")

    cap = cv2.VideoCapture("fall_videos/20240912_102739.mp4")

    while True:
        start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)

        for r in results:
            if r.keypoints is None:
                continue

            kpts_list = r.keypoints.xy.cpu().numpy()

            for i, kpts in enumerate(kpts_list):
                keypoints = kpts.tolist()

                # draw skeleton
                draw_skeleton(frame, keypoints)

                # bounding box
                box = r.boxes.xyxy[i].cpu().numpy().astype(int)
                x1, y1, x2, y2 = box

                # fall detection
                label = "Normal"
                color = (0, 255, 0)

                if is_fall(keypoints):
                    label = "FALL"
                    color = (0, 0, 255)

                # draw box + label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # calculate FPS
        fps = 1 / (time.time() - start)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        scale_percent = 50  # 50% 原尺寸
        width = int(frame.shape[1] * scale_percent / 100)
        height = int(frame.shape[0] * scale_percent / 100)
        dim = (width, height)
        resized_frame = cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)
        cv2.imshow("Fall Detection Demo", resized_frame)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
