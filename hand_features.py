import numpy as np

def landmarks_to_features(landmarks):
    points = np.array(
        [[point.x, point.y, point.z] for point in landmarks],
        dtype=np.float32,
    )

    centered = points - points[0]
    hand_size = np.linalg.norm(centered[9])

    if hand_size < 1e-6:
        raise ValueError("Hand size is too small to normalize reliably.")

    return (centered / hand_size).flatten()