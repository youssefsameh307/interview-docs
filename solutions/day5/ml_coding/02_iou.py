"""
Day 5 -- ML Coding Exercise 2: IoU Computation (10 min)

Intersection over Union (IoU) measures overlap between two bounding boxes.
Each box is represented as [x1, y1, x2, y2] where (x1, y1) is the
top-left corner and (x2, y2) is the bottom-right corner.

    IoU = intersection_area / union_area
    union_area = area_A + area_B - intersection_area

To find the intersection rectangle:
    inter_x1 = max(A_x1, B_x1)
    inter_y1 = max(A_y1, B_y1)
    inter_x2 = min(A_x2, B_x2)
    inter_y2 = min(A_y2, B_y2)
    width  = max(0, inter_x2 - inter_x1)
    height = max(0, inter_y2 - inter_y1)

If width or height is 0, the boxes don't overlap and IoU = 0.

Implement:
- iou: compute IoU between two boxes
- iou_matrix: compute pairwise IoU between two sets of boxes

Run: python 02_iou.py
"""

import numpy as np


def iou(box_a, box_b):
    """
    Compute IoU between two bounding boxes.

    Args:
        box_a: array-like [x1, y1, x2, y2]
        box_b: array-like [x1, y1, x2, y2]

    Returns:
        float: IoU value in [0, 1]
    """
    a = np.array(box_a, dtype=float)
    b = np.array(box_b, dtype=float)

    inter_x1 = max(a[0], b[0])
    inter_y1 = max(a[1], b[1])
    inter_x2 = min(a[2], b[2])
    inter_y2 = min(a[3], b[3])

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union_area = area_a + area_b - inter_area

    if union_area == 0:
        return 0.0
    return inter_area / union_area


def iou_matrix(boxes_a, boxes_b):
    """
    Compute pairwise IoU between two sets of boxes.

    Args:
        boxes_a: shape (N, 4)
        boxes_b: shape (M, 4)

    Returns:
        IoU matrix of shape (N, M) where entry [i, j] = iou(a_i, b_j)
    """
    N = boxes_a.shape[0]
    M = boxes_b.shape[0]
    result = np.zeros((N, M))
    for i in range(N):
        for j in range(M):
            result[i, j] = iou(boxes_a[i], boxes_b[j])
    return result


# --- Tests -------------------------------------------------------------------

def test_iou_perfect_overlap():
    a = [0, 0, 10, 10]
    b = [0, 0, 10, 10]
    assert abs(iou(a, b) - 1.0) < 1e-9, "Identical boxes should have IoU=1"


def test_iou_no_overlap():
    a = [0, 0, 5, 5]
    b = [10, 10, 20, 20]
    assert abs(iou(a, b) - 0.0) < 1e-9, "Non-overlapping boxes should have IoU=0"


def test_iou_partial_overlap():
    a = [0, 0, 10, 10]  # area = 100
    b = [5, 5, 15, 15]  # area = 100
    # intersection: [5,5] to [10,10] -> 5*5 = 25
    # union: 100 + 100 - 25 = 175
    expected = 25.0 / 175.0
    assert abs(iou(a, b) - expected) < 1e-9, f"Expected {expected}, got {iou(a, b)}"


def test_iou_contained():
    """Small box fully inside large box."""
    a = [0, 0, 10, 10]  # area = 100
    b = [2, 2, 5, 5]    # area = 9
    # intersection = 9, union = 100 + 9 - 9 = 100
    expected = 9.0 / 100.0
    assert abs(iou(a, b) - expected) < 1e-9


def test_iou_touching_edge():
    """Boxes share an edge but no area."""
    a = [0, 0, 5, 5]
    b = [5, 0, 10, 5]
    assert abs(iou(a, b) - 0.0) < 1e-9, "Edge-touching boxes have IoU=0"


def test_iou_matrix_shape():
    a = np.array([[0, 0, 10, 10], [5, 5, 15, 15]])
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [5, 5, 15, 15]])
    result = iou_matrix(a, b)
    assert result.shape == (2, 3), f"Expected (2,3), got {result.shape}"


def test_iou_matrix_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    result = iou_matrix(a, b)
    assert abs(result[0, 0] - 1.0) < 1e-9, "Same box should give IoU=1"
    assert abs(result[0, 1] - 0.0) < 1e-9, "Far box should give IoU=0"


if __name__ == "__main__":
    tests = [test_iou_perfect_overlap, test_iou_no_overlap,
             test_iou_partial_overlap, test_iou_contained,
             test_iou_touching_edge, test_iou_matrix_shape,
             test_iou_matrix_values]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")
