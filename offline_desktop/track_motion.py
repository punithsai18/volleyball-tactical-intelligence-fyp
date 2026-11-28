import numpy as np

def features(boxes):
    boxes = np.asarray(boxes, dtype=float)
    size = np.maximum(boxes[:, 2:] - boxes[:, :2], 1)
    center = boxes[:, :2] + size / 2
    scale = np.median(size[:, 1])
    motion = (center - center[0]) / scale
    shape = size / scale
    samples = np.arange(0, 16, 3)
    return np.r_[motion[samples].ravel(), shape[samples].ravel(),
                 np.ptp(motion, axis=0), np.ptp(shape, axis=0)]


