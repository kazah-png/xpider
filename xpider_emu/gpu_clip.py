"""Exact positive-W XY clip-space triangle preparation for the synthetic GPU."""

from fractions import Fraction


def clip_triangle_xy(vertices):
    """Clip three (X,Y,W) records against the four inclusive lateral planes.

    W is strictly positive in this subset, so perspective division is defined
    at every generated vertex. Keep rational homogeneous points until after
    clipping rather than rounding intersections or divided coordinates.
    """
    poly = [tuple(Fraction(v) for v in point) for point in vertices]
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        if not poly:
            break
        output = []
        prev = poly[-1]
        dprev = prev[2] + sign * prev[axis]
        for point in poly:
            d = point[2] + sign * point[axis]
            if (dprev < 0) != (d < 0):
                t = dprev / (dprev - d)
                crossing = tuple(a + t * (b - a) for a, b in zip(prev, point))
                if not output or crossing != output[-1]:
                    output.append(crossing)
            if d >= 0 and (not output or point != output[-1]):
                output.append(point)
            prev, dprev = point, d
        if len(output) > 1 and output[0] == output[-1]:
            output.pop()
        poly = output
    return tuple(poly)


def screen_triangle_list(vertices, x, y, width, height):
    """Project clipped points once, then emit the surviving fan in input order."""
    polygon = clip_triangle_xy(vertices)
    normalized = [(px / w, py / w) for px, py, w in polygon]
    area = sum(a[0] * b[1] - a[1] * b[0]
               for a, b in zip(normalized, normalized[1:] + normalized[:1]))
    if area == 0:
        return []
    points = []
    for px, py, w in polygon:
        # Exact rational division and one round-half-toward-positive-infinity.
        sx = x + ((w + px) * width + w) // (2 * w)
        sy = y + ((w - py) * height + w) // (2 * w)
        point = (sx, sy)
        if not points or point != points[-1]:
            points.append(point)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    result = []
    for i in range(1, len(points) - 1):
        a, b, c = points[0], points[i], points[i + 1]
        cross = ((b[0] - a[0]) * (c[1] - a[1]) -
                 (b[1] - a[1]) * (c[0] - a[0]))
        # Y reversal flips the exact winding. Integer rounding can collapse
        # tiny fan triangles or even flip one; do not emit those artifacts.
        if cross * area < 0:
            result.extend((a, b, c))
    return result
