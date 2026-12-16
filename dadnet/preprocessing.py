import os
import cv2
import numpy as np
from typing import Optional, Tuple
import re


def align_and_crop_face(
    image: np.ndarray,
    face_detector,
    shape_predictor,
    target_size: Tuple[int, int] = (224, 224),
    forehead_extension: float = 0.3,
    horizontal_extension: float = 0.1,
) -> Optional[np.ndarray]:
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    faces = face_detector(gray, 1)
    if len(faces) == 0:
        return None

    face = max(faces, key=lambda rect: rect.width() * rect.height())

    shape = shape_predictor(gray, face)
    landmarks = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)])

    forehead_ext = int(forehead_extension * (landmarks[8, 1] - landmarks[19, 1]))
    side_ext = int(horizontal_extension * face.width())
    x_min = max(0, face.left() - side_ext)
    y_min = max(0, face.top() - forehead_ext)
    x_max = min(image.shape[1], face.right() + side_ext)
    y_max = min(image.shape[0], face.bottom())

    face_img = image[y_min:y_max, x_min:x_max]

    if face_img.size == 0:
        return None

    face_img = cv2.resize(face_img, (target_size[1], target_size[0]))

    return face_img


def compute_optical_flow(onset: np.ndarray, apex: np.ndarray) -> np.ndarray:
    def gray(image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    estimator = cv2.optflow.DualTVL1OpticalFlow_create()
    return estimator.calc(gray(onset), gray(apex), None)


def process_video_clip(
    onset_path: str,
    apex_path: str,
    face_detector,
    shape_predictor,
    target_size: Tuple[int, int] = (224, 224),
    frame_paths=None,
    *,
    return_paths=False,
):
    if frame_paths is None:
        directory = os.path.dirname(onset_path)
        if os.path.abspath(directory) != os.path.abspath(os.path.dirname(apex_path)):
            raise ValueError(
                "Provide chronological frame_paths when frames use different directories"
            )

        def natural_key(path):
            return [
                int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path)
            ]

        frame_paths = sorted(
            [
                os.path.join(directory, name)
                for name in os.listdir(directory or ".")
                if name.lower().endswith(
                    (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
                )
            ],
            key=natural_key,
        )
    frame_paths = [os.path.abspath(path) for path in frame_paths]
    cache = {}

    def nearest_valid(path):
        index = frame_paths.index(os.path.abspath(path))
        for distance in range(len(frame_paths)):
            neighbors = (
                [index] if distance == 0 else [index - distance, index + distance]
            )
            for neighbor in neighbors:
                if not 0 <= neighbor < len(frame_paths):
                    continue
                if neighbor not in cache:
                    image = cv2.imread(frame_paths[neighbor])
                    cache[neighbor] = (
                        align_and_crop_face(
                            image, face_detector, shape_predictor, target_size
                        )
                        if image is not None
                        else None
                    )
                if cache[neighbor] is not None:
                    return cache[neighbor], frame_paths[neighbor]
        raise ValueError("No valid localized face in the clip")

    onset_face, resolved_onset = nearest_valid(onset_path)
    apex_face, resolved_apex = nearest_valid(apex_path)
    flow = compute_optical_flow(onset_face, apex_face)
    return (flow, resolved_onset, resolved_apex) if return_paths else flow
