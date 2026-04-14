"""
Day 5 -- ML Coding Exercise 3: Non-Maximum Suppression (25 min)

Object detectors output many overlapping bounding boxes for the same
object. NMS keeps only the best one per object:

    1. Sort detections by confidence score (descending).
    2. Pick the top detection, add to output.
    3. Remove all remaining detections with IoU > threshold
       relative to the picked detection.
    4. Repeat from step 2 until no detections remain.

NMS is greedy: it always keeps the highest-confidence box and suppresses
anything that overlaps too much with it. The threshold (typically 0.5)
controls how aggressive the suppression is.

Implement:
- nms: given boxes, scores, and IoU threshold, return indices of kept boxes

Run: python 03_nms.py
"""

import numpy as np


def iou(box_a, box_b):
    """
    Compute IoU between two boxes [x1, y1, x2, y2].
    """
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area

    if union_area == 0:
        return 0.0
    return inter_area / union_area


def nms(boxes, scores, iou_threshold=0.5):
    """
    Non-Maximum Suppression.

    Args:
        boxes: np.ndarray of shape (N, 4), each row [x1, y1, x2, y2]
        scores: np.ndarray of shape (N,), confidence scores
        iou_threshold: float, suppress boxes with IoU > this

    Returns:
        List of indices (into the original boxes array) that survive NMS,
        in order of decreasing confidence.
    """
    order = np.argsort(scores)[::-1].tolist()
    kept = []

    while order:
        current = order.pop(0)
        kept.append(current)

        remaining = []
        for idx in order:
            if iou(boxes[current], boxes[idx]) <= iou_threshold:
                remaining.append(idx)
        order = remaining

    return kept


# --- Tests -------------------------------------------------------------------

def test_nms_single_box():
    boxes = np.array([[0, 0, 10, 10]], dtype=float)
    scores = np.array([0.9])
    kept = nms(boxes, scores)
    assert list(kept) == [0], f"Single box should survive: {kept}"


def test_nms_no_overlap():
    """Non-overlapping boxes should all survive."""
    boxes = np.array([[0, 0, 5, 5],
                      [10, 10, 20, 20],
                      [30, 30, 40, 40]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])
    kept = nms(boxes, scores)
    assert list(kept) == [0, 1, 2], f"All should survive: {kept}"


def test_nms_full_overlap():
    """Identical boxes: only the highest-scoring one survives."""
    boxes = np.array([[0, 0, 10, 10],
                      [0, 0, 10, 10],
                      [0, 0, 10, 10]], dtype=float)
    scores = np.array([0.7, 0.9, 0.5])
    kept = nms(boxes, scores)
    assert kept[0] == 1, f"Highest score (index 1) should be first: {kept}"
    assert len(kept) == 1, f"Only one should survive: {kept}"


def test_nms_partial_overlap():
    """Worked example from the theory doc."""
    boxes = np.array([[0, 0, 10, 10],    # A
                      [2, 2, 11, 11],     # B: overlaps A heavily
                      [7, 0, 17, 10],     # C: partial overlap with A
                      [15, 0, 25, 10]],   # D: no overlap with A
                     dtype=float)
    scores = np.array([0.9, 0.75, 0.6, 0.5])
    kept = nms(boxes, scores, iou_threshold=0.5)
    assert kept[0] == 0, "A should be first (highest score)"
    assert 1 not in kept, "B should be suppressed by A"


def test_nms_threshold_effect():
    """Higher threshold -> more boxes survive."""
    boxes = np.array([[0, 0, 10, 10],
                      [1, 1, 11, 11]], dtype=float)
    scores = np.array([0.9, 0.8])

    kept_strict = nms(boxes, scores, iou_threshold=0.3)
    kept_loose = nms(boxes, scores, iou_threshold=0.95)

    assert len(kept_strict) <= len(kept_loose), \
        f"Stricter threshold should keep fewer: {len(kept_strict)} vs {len(kept_loose)}"


def test_nms_order():
    """Output should be ordered by descending confidence."""
    boxes = np.array([[0, 0, 5, 5],
                      [50, 50, 60, 60],
                      [100, 100, 110, 110]], dtype=float)
    scores = np.array([0.3, 0.9, 0.6])
    kept = nms(boxes, scores)
    # No overlaps, so all survive. Order by score: index 1, 2, 0
    assert list(kept) == [1, 2, 0], f"Expected [1,2,0], got {kept}"


if __name__ == "__main__":
    tests = [test_nms_single_box, test_nms_no_overlap,
             test_nms_full_overlap, test_nms_partial_overlap,
             test_nms_threshold_effect, test_nms_order]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")
