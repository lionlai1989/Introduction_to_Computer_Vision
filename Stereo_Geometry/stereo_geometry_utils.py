import numpy as np

rainbow_colors = [
    (255, 0, 0),  # Bright Red
    (255, 165, 0),  # Bright Orange
    (255, 255, 0),  # Bright Yellow
    (0, 255, 0),  # Bright Green
    (0, 0, 255),  # Bright Blue
    (125, 0, 255),  # Bright Indigo
    (186, 85, 211),  # Bright Violet
]


def compute_epiline_y_coord(normal, x_coord):
    """Solve ax + by + c = 0 for y. A vertical line has no unique y."""
    a, b, c = normal
    return np.divide(-(a * x_coord + c), b, out=np.full(b.shape, np.nan), where=b != 0)


def compute_epiline_x_coord(normal, y_coord):
    """Solve ax + by + c = 0 for x. A horizontal line has no unique x."""
    a, b, c = normal
    return np.divide(-(b * y_coord + c), a, out=np.full(a.shape, np.nan), where=a != 0)


def get_epipolar_line(fundamenta_matrix, left_point, right_image):
    """Span the image left to right for shallow lines and top to bottom for steep ones."""
    height, width = right_image.shape[:2]
    lines = fundamenta_matrix @ left_point
    a, b, _ = lines
    # Solve for the coordinate with the larger coefficient to avoid tiny divisors.
    shallow = np.abs(b) >= np.abs(a)
    x1, y1, x2, y2 = np.zeros((4, lines.shape[1]))
    x2[shallow] = width - 1
    y1[shallow] = compute_epiline_y_coord(lines[:, shallow], 0)
    y2[shallow] = compute_epiline_y_coord(lines[:, shallow], width - 1)

    y2[~shallow] = height - 1
    x1[~shallow] = compute_epiline_x_coord(lines[:, ~shallow], 0)
    x2[~shallow] = compute_epiline_x_coord(lines[:, ~shallow], height - 1)
    return x1, y1, x2, y2


def read_keypoints(file: str):
    pts = np.loadtxt(file)  # (N, 2) or (N, 3)
    num_pts = pts.shape[0]
    return np.concatenate((pts.T, np.ones((1, num_pts))), axis=0)  # (3, N) or (4, N)


def normalize_image_points(image_points, avg_distance=np.sqrt(2)):
    # image_points: (3, N)
    # Return homogenous coord (3, N)
    n_pts = image_points.shape[1]

    # Compute the centroid of the image points
    centroid = np.mean(image_points, axis=1, keepdims=True)

    # Translate image points to the origin
    translated_points = image_points - centroid
    assert translated_points[2, 0] == 0 and translated_points[2, 1] == 0

    # Compute the scale factor
    scale_factor = np.mean(np.linalg.norm(translated_points, axis=0))
    scale_factor = scale_factor / avg_distance

    # # Create the similarity transformation matrix
    scale = np.array(
        [
            [1 / scale_factor, 0, 0],
            [0, 1 / scale_factor, 0],
            [0, 0, 1],
        ]
    )
    matrix = np.array(
        [
            [1, 0, -centroid[0, 0]],
            [0, 1, -centroid[1, 0]],
            [0, 0, 1],
        ]
    )
    matrix = np.dot(scale, matrix)
    return np.dot(matrix, image_points), matrix


def normalize_space_points(space_points, avg_distance=np.sqrt(3)):
    # space_points: (4, N)
    # Return homogenous coord (4, N)
    n_pts = space_points.shape[1]

    # Compute the centroid of the image points
    centroid = np.mean(space_points, axis=1, keepdims=True)

    # Translate image points to the origin
    translated_points = space_points - centroid
    assert translated_points[3, 0] == 0 and translated_points[3, 1] == 0

    # Compute the scale factor
    scale_factor = np.mean(np.linalg.norm(translated_points, axis=0))
    scale_factor = scale_factor / avg_distance

    # Create the similarity transformation matrix
    matrix = np.array(
        [
            [1, 0, 0, -centroid[0, 0]] / scale_factor,
            [0, 1, 0, -centroid[1, 0]] / scale_factor,
            [0, 0, 1, -centroid[2, 0]] / scale_factor,
            [0, 0, 0, 1],
        ]
    )
    return np.dot(matrix, space_points), matrix


def average_distance_to_origin(points):
    # Homogeneous points: (3, N) or (4, N)
    assert points.shape[0] == 3 or points.shape[0] == 4
    n_pts = points.shape[1]
    s = np.sum(np.multiply(points[:-1, :], points[:-1, :]), axis=0)
    dist = np.sqrt(s)
    return np.sum(dist) / n_pts


def plot_line(im, x1, y1, x2, y2, colour):
    """Draw the visible part of a line segment on the RGB image in place."""
    if not np.isfinite([x1, y1, x2, y2]).all():
        return

    # For steep lines, swap axes so we always sample along the longer dimension.
    if abs(y2 - y1) > abs(x2 - x1):
        im = im.swapaxes(0, 1)
        x1, y1, x2, y2 = y1, x1, y2, x2
    if x1 > x2:
        x1, y1, x2, y2 = x2, y2, x1, y1

    height, width = im.shape[:2]
    start, stop = max(0, round(x1)), min(width - 1, round(x2))
    if start > stop:
        return
    x = np.arange(start, stop + 1)
    if x1 == x2:
        y = np.full(x.shape, y1)
    else:
        y = np.interp(x, [x1, x2], [y1, y2])
    y = np.rint(y)
    inside = (y >= 0) & (y < height)
    im[y[inside].astype(int), x[inside]] = colour


def draw_epipolar_line_in_image(left_points, right_image, fundamental_matrix):
    """Return a copy of the target image with one epipolar line per source point."""
    ret = right_image.copy()
    assert fundamental_matrix.shape == (3, 3)
    assert left_points.shape[0] == 3
    n_pts = left_points.shape[1]

    x1, y1, x2, y2 = get_epipolar_line(
        fundamenta_matrix=fundamental_matrix,
        left_point=left_points,
        right_image=ret,
    )

    for i in range(n_pts):
        plot_line(
            im=ret,
            x1=x1[i],
            y1=y1[i],
            x2=x2[i],
            y2=y2[i],
            colour=rainbow_colors[i % len(rainbow_colors)],
        )
    return ret
