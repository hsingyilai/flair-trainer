"""Draw a pose skeleton on a video, to check how well pose estimation handles flair.

Usage:
    python draw_skeleton.py videos/my_flair.mp4
    python draw_skeleton.py videos/my_flair.mp4 --mode image

Reading the output video:
    orange             the side the model thinks is your LEFT
    blue               the side the model thinks is your RIGHT
    grey / hollow      low confidence, the model is mostly guessing
"""

import argparse
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{size}/float16/latest/pose_landmarker_{size}.task"
)

# Colours are BGR, as OpenCV expects.
LEFT_COLOR = (0, 140, 255)
RIGHT_COLOR = (255, 190, 0)
CENTER_COLOR = (255, 255, 255)
UNSURE_COLOR = (140, 140, 140)
VISIBILITY_THRESHOLD = 0.5

# Landmarks 1-10 are face details that only add clutter. 0 is the nose.
JOINTS = [0, *range(11, 33)]
BONES = [
    (c.start, c.end)
    for c in vision.PoseLandmarksConnections.POSE_LANDMARKS
    if c.start >= 11 and c.end >= 11
]
JOINT_GROUPS = {
    "shoulders": (11, 12),
    "elbows": (13, 14),
    "wrists": (15, 16),
    "hips": (23, 24),
    "knees": (25, 26),
    "ankles": (27, 28),
}


def joint_color(index):
    if index == 0:
        return CENTER_COLOR
    # From the shoulders down, odd indices are left and even indices are right.
    return LEFT_COLOR if index % 2 else RIGHT_COLOR


def draw_pose(frame, landmarks):
    height, width = frame.shape[:2]
    thickness = max(2, round(min(height, width) / 240))
    points = [(round(p.x * width), round(p.y * height)) for p in landmarks]
    sure = [p.visibility >= VISIBILITY_THRESHOLD for p in landmarks]

    for a, b in BONES:
        if sure[a] and sure[b]:
            # A bone joining the two sides (shoulder line, hip line) is white.
            color = joint_color(a) if a % 2 == b % 2 else CENTER_COLOR
            cv2.line(frame, points[a], points[b], color, thickness, cv2.LINE_AA)
        else:
            cv2.line(frame, points[a], points[b], UNSURE_COLOR, thickness // 2, cv2.LINE_AA)

    for i in JOINTS:
        fill = cv2.FILLED if sure[i] else thickness // 2
        cv2.circle(frame, points[i], thickness * 2, joint_color(i), fill, cv2.LINE_AA)


def draw_label(frame, text, line, color=CENTER_COLOR):
    scale = max(0.5, min(frame.shape[:2]) / 900)
    origin = (10, round(35 * scale * line))
    # Dark outline first so the text stays readable on any background.
    for ink, weight in (((0, 0, 0), 5), (color, 2)):
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, weight, cv2.LINE_AA)


def ensure_model(size):
    path = MODEL_DIR / f"pose_landmarker_{size}.task"
    if not path.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        print(f"Downloading the {size} pose model to {path} ...")
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL.format(size=size), partial)
        partial.replace(path)  # only a complete download gets the real name
    return path


def process_video(input_path, output_path, model_size, mode, confidence):
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        sys.exit(f"Could not open video: {input_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps > 0:
        print("The video does not report a frame rate, assuming 30 fps.")
        fps = 30.0
    expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    video_mode = mode == "video"
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model(model_size))),
        running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=confidence,
        min_pose_presence_confidence=confidence,
        min_tracking_confidence=confidence,
    )

    writer = None
    frame_count = found_count = gap = longest_gap = 0
    visibility = {name: 0.0 for name in JOINT_GROUPS}

    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                if video_mode:
                    result = landmarker.detect_for_video(image, round(frame_count * 1000 / fps))
                else:
                    result = landmarker.detect(image)

                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]
                    draw_pose(frame, landmarks)
                    found_count += 1
                    gap = 0
                    for name, (left, right) in JOINT_GROUPS.items():
                        visibility[name] += (landmarks[left].visibility + landmarks[right].visibility) / 2
                else:
                    draw_label(frame, "NO POSE", line=2, color=(0, 0, 255))
                    gap += 1
                    longest_gap = max(longest_gap, gap)

                draw_label(frame, f"frame {frame_count}  {frame_count / fps:.2f}s", line=1)

                # Size the writer from a real frame: phone videos carry rotation
                # metadata, so the reported width and height can be swapped.
                if writer is None:
                    height, width = frame.shape[:2]
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                    )
                    if not writer.isOpened():
                        sys.exit(f"Could not create output video: {output_path}")
                writer.write(frame)

                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"  {frame_count}/{expected_frames} frames", flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        sys.exit(f"No frames could be read from: {input_path}")

    print(f"\nSaved: {output_path}")
    print(f"Pose found in {found_count}/{frame_count} frames ({found_count / frame_count:.0%})")
    print(f"Longest stretch with no pose: {longest_gap} frames ({longest_gap / fps:.2f}s)")
    if found_count:
        print("Average confidence per joint (the model's own estimate, not measured accuracy):")
        for name, total in visibility.items():
            print(f"  {name:<10}{total / found_count:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Draw a pose skeleton on a video.")
    parser.add_argument("video", type=Path, help="input video file")
    parser.add_argument("-o", "--output", type=Path, help="output .mp4 (default: outputs/...)")
    parser.add_argument(
        "--model", choices=["lite", "full", "heavy"], default="heavy",
        help="heavy is the most accurate and the slowest (default: heavy)",
    )
    parser.add_argument(
        "--mode", choices=["video", "image"], default="video",
        help="video tracks the body between frames, image detects each frame from scratch "
        "(default: video)",
    )
    parser.add_argument(
        "--confidence", type=float, default=0.5,
        help="0 to 1; lower accepts shakier detections (default: 0.5)",
    )
    args = parser.parse_args()

    if not args.video.is_file():
        parser.error(f"video not found: {args.video}")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")

    output = args.output or OUTPUT_DIR / f"{args.video.stem}_{args.model}_{args.mode}.mp4"
    if output.resolve() == args.video.resolve():
        parser.error("the output would overwrite the input video")

    process_video(args.video, output, args.model, args.mode, args.confidence)


if __name__ == "__main__":
    main()
