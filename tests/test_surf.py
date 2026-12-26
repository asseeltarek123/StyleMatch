"""SURF: each step on small examples with a known answer, then matching of turned and resized pictures."""
import cv2
import numpy as np
import pytest

from stylematch.matching import match_crops
from stylematch.surf import (box_sum, describe_points, filter_sizes, find_keypoints, haar, hessian_response,
                             integral_image, main_directions, surf)

THRESHOLD = 1e-4


def blob(x, y, radius, side=100):
    """A dark blurred disc on white."""
    image = np.full((side, side), 255, np.uint8)
    cv2.circle(image, (x, y), radius, 0, -1)
    return cv2.GaussianBlur(image, (0, 0), 2)


def pattern(seed=0):
    """A colourful print: random discs and rectangles."""
    rng = np.random.default_rng(seed)
    image = np.full((200, 160, 3), 240, np.uint8)
    for _ in range(45):
        x, y, size = int(rng.integers(15, 145)), int(rng.integers(15, 185)), int(rng.integers(3, 12))
        colour = tuple(int(v) for v in rng.integers(0, 256, 3))
        if rng.random() < 0.5:
            cv2.circle(image, (x, y), size, colour, -1)
        else:
            cv2.rectangle(image, (x - size, y - size // 2), (x + size, y + size), colour, -1)
    return cv2.GaussianBlur(image, (0, 0), 0.8)


def test_box_sum_equals_the_real_sum():
    grey = np.random.default_rng(0).random((30, 40))
    integral = integral_image(grey)
    assert box_sum(integral, 5, 7, 11, 13) == pytest.approx(grey[5:16, 7:20].sum())
    assert box_sum(integral, -5, 30, 10, 50) == pytest.approx(grey[:5, 30:].sum())  # partly outside


def test_filter_sizes_are_those_of_the_paper():
    assert [filter_sizes(o) for o in (1, 2, 3)] == [[9, 15, 21, 27], [15, 27, 39, 51], [27, 51, 75, 99]]


@pytest.mark.parametrize("size", (9, 15, 27, 51))
def test_filters_ignore_flat_areas_and_even_slopes(size):
    slope = np.add.outer(np.arange(80) * 0.003, np.arange(90) * 0.005)
    for grey in (np.full((80, 90), 0.7), slope):
        assert np.abs(hessian_response(integral_image(grey), size)).max() < 1e-12


def test_a_blob_is_found_at_its_centre_and_a_larger_one_at_a_larger_scale():
    scales = []
    for radius in (6, 12):
        integral = integral_image(blob(48, 53, radius) / 255)
        points = find_keypoints(integral, THRESHOLD)
        values = [hessian_response(integral, round(s * 9 / 1.2))[int(y), int(x)] for x, y, s, _ in points]
        x, y, scale, _ = points[int(np.argmax(values))]
        assert abs(x - 48) <= 1 and abs(y - 53) <= 1
        scales.append(scale)
    assert scales[1] > scales[0]


def test_wavelets_and_main_direction_point_from_dark_to_bright():
    rows, columns = np.mgrid[:101, :101]
    for degrees in (0, 40, 90, 200, 300):
        a = np.radians(degrees)
        integral = integral_image(0.5 + 0.003 * ((columns - 50) * np.cos(a) + (rows - 50) * np.sin(a)))
        found = np.degrees(main_directions(integral, np.array([[50, 50, 2.0]])))[0]
        assert abs((found - degrees + 180) % 360 - 180) < 6
    dx, dy = haar(integral_image(columns / 100), 50, 50, 4)
    assert dx > 0 and dy == pytest.approx(0, abs=1e-6)


def test_descriptor_ignores_brightness_and_contrast():
    grey = cv2.cvtColor(pattern(), cv2.COLOR_RGB2GRAY) / 255
    integral, changed = integral_image(grey), integral_image(0.5 * grey + 0.2)
    points = find_keypoints(integral, THRESHOLD)
    direction, other = main_directions(integral, points), main_directions(changed, points)
    assert np.abs(np.degrees(direction - other)).max() < 2  # rounding can move a wavelet over the window's edge
    a, b = describe_points(integral, points, direction), describe_points(changed, points, direction)
    assert a.shape == (len(points), 64) and np.abs(a - b).max() <= 1


def test_a_plain_or_tiny_crop_has_no_keypoints():
    for shape in ((120, 80, 3), (8, 8, 3)):
        points, descriptors = surf(np.full(shape, 180, np.uint8), 2, THRESHOLD)
        assert points.shape == (0, 5) and descriptors.shape == (0, 64)


@pytest.mark.parametrize("angle, scale", ((0, 1), (20, 1), (45, 1), (90, 1), (180, 1), (0, 1.5), (30, 0.8)))
def test_a_turned_or_resized_print_is_matched_correctly(angle, scale):
    image, centre = pattern(), (80, 100)
    matrix = cv2.getRotationMatrix2D(centre, angle, scale)
    matrix[:, 2] += (150 - centre[0], 150 - centre[1])
    turned = cv2.warpAffine(image, matrix, (300, 300), flags=cv2.INTER_AREA, borderValue=(240, 240, 240))
    cv2.setRNGSeed(0)
    found = match_crops(*surf(image, 2, THRESHOLD), *surf(turned, 2, THRESHOLD), ratio=0.8, threshold=4)
    assert found["inliers"] >= 15
    assert np.allclose(found["matrix"] @ (80, 100, 1), matrix @ (80, 100, 1), atol=3)


def test_another_print_gives_few_inliers():
    cv2.setRNGSeed(0)
    same = match_crops(*surf(pattern(0), 2, THRESHOLD), *surf(pattern(0), 2, THRESHOLD), 0.8, 4)["inliers"]
    other = match_crops(*surf(pattern(0), 2, THRESHOLD), *surf(pattern(1), 2, THRESHOLD), 0.8, 4)["inliers"]
    assert same >= 50 and other <= 0.2 * same
