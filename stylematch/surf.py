"""SURF (Speeded-Up Robust Features), written from scratch with NumPy (Member 7).

The steps, as in section 9 of the course and in Bay et al. (2008):
1. integral image: afterwards the sum of any rectangle costs four look-ups
2. box filters of growing size approximate the second derivatives Dxx, Dyy and Dxy
3. the determinant of the Hessian matrix is large at blobs; its local maxima are the keypoints
4. Haar wavelets around a keypoint give its main direction, so a turned photo gives the same description
5. Haar wavelets in a 4x4 grid, turned to that direction, give 4 x 4 x 4 = 64 numbers: the descriptor

Simplified: keypoints are not refined between pixels and between filter sizes.
OpenCV's own SURF is not used: it is not in the standard package.
"""
import cv2
import numpy as np
from scipy.ndimage import maximum_filter

OCTAVES = 3
WINDOW = np.pi / 3       # width of the sliding window for the main direction: 60 degrees
DESCRIPTOR_LENGTH = 512  # descriptors are stored as whole numbers, so distances are exact


def filter_sizes(octave):
    """The four filter sizes of an octave (1, 2, 3): 9 15 21 27, then 15 27 39 51, then 27 51 75 99."""
    step = 6 * 2 ** (octave - 1)
    return [3 + step * (i + 1) for i in range(4)]


def integral_image(grey):
    """Value (r, c) is the sum of all pixels above row r and left of column c."""
    return np.pad(grey.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))


def box_sum(integral, top, left, height, width):
    """Sum of the pixels in a rectangle. All arguments may be arrays. Parts outside the image count as 0."""
    rows, columns = integral.shape[0] - 1, integral.shape[1] - 1
    r1, r2 = np.clip(top, 0, rows), np.clip(top + height, 0, rows)
    c1, c2 = np.clip(left, 0, columns), np.clip(left + width, 0, columns)
    return integral[r2, c2] - integral[r1, c2] - integral[r2, c1] + integral[r1, c1]


def hessian_response(integral, size):
    """Determinant of the approximated Hessian matrix at every pixel, for one filter size."""
    rows, columns = integral.shape[0] - 1, integral.shape[1] - 1
    lobe, half = size // 3, size // 2
    long, side = 2 * lobe - 1, lobe - 1  # length of a lobe, and its distance to the centre
    response = np.zeros((rows, columns))
    if min(rows, columns) <= 2 * half:
        return response  # the filter does not fit into the image

    def corner(down, right):
        """The integral image, moved: one value for every pixel where the whole filter is inside the image."""
        return integral[half + down:rows - half + down, half + right:columns - half + right]

    def box(top, left, height, width):
        """Sum of a rectangle for all these pixels at once. Its position is relative to the pixel."""
        return (corner(top + height, left + width) - corner(top, left + width)
                - corner(top + height, left) + corner(top, left))

    # Three lobes with the weights 1, -2, 1: the whole box minus three times the middle.
    dyy = box(-half, -side, size, long) - 3 * box(-(lobe // 2), -side, lobe, long)
    dxx = box(-side, -half, long, size) - 3 * box(-side, -(lobe // 2), long, lobe)
    # Four squares around the centre with the weights 1, -1, -1, 1.
    dxy = box(-lobe, -lobe, lobe, lobe) + box(1, 1, lobe, lobe) - box(-lobe, 1, lobe, lobe) - box(1, -lobe, lobe, lobe)

    dxx, dyy, dxy = (d / size ** 2 for d in (dxx, dyy, dxy))  # so that different sizes can be compared
    response[half:rows - half, half:columns - half] = dxx * dyy - (0.9 * dxy) ** 2  # 0.9 corrects the box filters
    return response


def find_keypoints(integral, threshold):
    """x, y, scale and response of every point that beats its 26 neighbours in position and filter size."""
    found = [np.zeros((0, 4))]
    for octave in range(1, OCTAVES + 1):
        sizes = filter_sizes(octave)
        stack = np.array([hessian_response(integral, s) for s in sizes])
        best = (stack == maximum_filter(stack, size=3)) & (stack > threshold)
        for layer in (1, 2):  # the first and last size have no neighbour on one side
            y, x = np.nonzero(best[layer])
            found.append(np.stack([x, y, np.full(len(x), 1.2 * sizes[layer] / 9), stack[layer][y, x]], axis=1))
    return np.concatenate(found)


def haar(integral, x, y, side):
    """Haar wavelets of 2*side pixels at the points x, y: right minus left half, and bottom minus top half.

    A wavelet that is partly outside the image gives 0. Otherwise the outside would look like a black edge.
    """
    left, top, full = x - side, y - side, 2 * side
    dx = box_sum(integral, top, x, full, side) - box_sum(integral, top, left, full, side)
    dy = box_sum(integral, y, left, side, full) - box_sum(integral, top, left, side, full)
    inside = (left >= 0) & (top >= 0) & (left + full < integral.shape[1]) & (top + full < integral.shape[0])
    return dx * inside, dy * inside


def sample(integral, points, right, down, angle, wavelet):
    """Haar wavelets at a pattern of positions around every keypoint, turned by its angle.

    `right` and `down` are the pattern, and `wavelet` half the wavelet size, all in units of the scale.
    """
    x, y, scale = (points[:, i, None] for i in range(3))
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    column = np.rint(x + scale * (right * cos - down * sin)).astype(int)
    row = np.rint(y + scale * (right * sin + down * cos)).astype(int)
    dx, dy = haar(integral, column, row, np.maximum(1, np.rint(wavelet * scale)).astype(int))
    return dx * cos + dy * sin, dy * cos - dx * sin  # along and across the direction of the keypoint


def main_directions(integral, points):
    """The direction in which the wavelets around each keypoint are strongest, in radians."""
    right, down = (v.ravel() for v in np.meshgrid(np.arange(-6, 7), np.arange(-6, 7)))
    circle = right ** 2 + down ** 2 <= 36
    right, down = right[circle], down[circle]
    dx, dy = sample(integral, points, right, down, np.zeros(len(points)), wavelet=2)
    weight = np.exp(-(right ** 2 + down ** 2) / (2 * 2.5 ** 2))
    dx, dy = dx * weight, dy * weight

    angles, best, direction = np.arctan2(dy, dx), np.full(len(points), -1.0), np.zeros(len(points))
    for start in np.arange(0, 2 * np.pi, np.pi / 36):  # slide the window in steps of 5 degrees
        inside = (angles - start) % (2 * np.pi) < WINDOW
        sum_x, sum_y = (dx * inside).sum(axis=1), (dy * inside).sum(axis=1)
        strength = np.hypot(sum_x, sum_y)
        better = strength > best
        best[better], direction[better] = strength[better], np.arctan2(sum_y, sum_x)[better]
    return direction


def describe_points(integral, points, direction):
    """64 numbers for each keypoint: sums of dx, |dx|, dy and |dy| in each square of a 4x4 grid."""
    steps = np.arange(20) - 9.5  # 20 x 20 samples, 5 x 5 in each square
    right, down = (v.ravel() for v in np.meshgrid(steps, steps))
    dx, dy = sample(integral, points, right, down, direction, wavelet=1)
    weight = np.exp(-(right ** 2 + down ** 2) / (2 * 3.3 ** 2))  # samples near the keypoint count more
    dx, dy = dx * weight, dy * weight
    values = np.stack([dx, np.abs(dx), dy, np.abs(dy)], axis=-1)
    squares = values.reshape(len(points), 4, 5, 4, 5, 4).sum(axis=(2, 4)).reshape(len(points), 64)
    length = np.linalg.norm(squares, axis=1, keepdims=True)  # length 1: more or less contrast changes nothing
    return np.rint(squares / np.maximum(length, 1e-9) * DESCRIPTOR_LENGTH).astype(np.int16)


def surf(crop, enlarge, threshold):
    """SURF keypoints (x, y, size, angle, response) in crop pixels and their descriptors (n, 64).

    Built like `sift` in features.py, so matching.py works with both.
    """
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if enlarge != 1:
        grey = cv2.resize(grey, None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
    integral = integral_image(grey / 255.0)
    points = find_keypoints(integral, threshold)
    direction = main_directions(integral, points)
    x, y, scale, response = points.T
    keypoints = np.stack([x / enlarge, y / enlarge, 2 * scale / enlarge, np.degrees(direction) % 360, response], axis=1)
    return keypoints.astype(np.float32), describe_points(integral, points, direction)
