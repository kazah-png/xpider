"""Exact positive-W clip-space triangle preparation for the synthetic GPU."""

from fractions import Fraction


def clip_triangle_xy(vertices):
    """Clip three (X,Y,W) records against the four inclusive lateral planes.

    W is strictly positive in this subset, so perspective division is defined
    at every generated vertex. Keep rational homogeneous points until after
    clipping rather than rounding intersections or divided coordinates.
    """
    return _clip(vertices, depth=False)


def clip_triangle_xyz(vertices):
    """Clip (X,Y,Z,W) against the lateral planes and 0 <= Z <= W."""
    return _clip(vertices, depth=True)


def clip_triangle_rgba(vertices):
    """Clip XYZ/W with screen-affine RGBA attributes carried as C*W.

    At a homogeneous crossing, linearly interpolating C*W and W and
    then dividing recovers the attribute at the same divided point.
    This is noperspective color, not a perspective-correct varying.
    """
    weighted = [(x, y, z, *((rgba >> shift & 255) * w
                             for shift in (0, 8, 16, 24)), w)
                for x, y, z, w, rgba in vertices]
    return _clip(weighted, depth=True)


def _clip(vertices, *, depth):
    poly = [tuple(Fraction(v) for v in point) for point in vertices]
    planes = [lambda p: p[-1] + p[0], lambda p: p[-1] - p[0],
              lambda p: p[-1] + p[1], lambda p: p[-1] - p[1]]
    if depth:
        planes.extend((lambda p: p[2], lambda p: p[-1] - p[2]))
    for distance in planes:
        if not poly:
            break
        output = []
        prev = poly[-1]
        dprev = distance(prev)
        for point in poly:
            d = distance(point)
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
    return _screen_fan(clip_triangle_xy(vertices), x, y, width, height, depth=False)


def screen_depth_triangle_list(vertices, x, y, width, height):
    """Emit integer XY and normalized D32 after exact six-plane clipping."""
    return _screen_fan(clip_triangle_xyz(vertices), x, y, width, height, depth=True)


def screen_color_triangle_list(vertices, x, y, width, height):
    """Emit the existing integer XY/D32/RGBA screen-affine record."""
    return _screen_fan(clip_triangle_rgba(vertices), x, y, width, height,
                       depth=True, color=True)


def _screen_fan(polygon, x, y, width, height, *, depth, color=False):
    normalized = [(p[0] / p[-1], p[1] / p[-1]) for p in polygon]
    area = sum(a[0] * b[1] - a[1] * b[0]
               for a, b in zip(normalized, normalized[1:] + normalized[:1]))
    if area == 0:
        return []
    points = []
    for p in polygon:
        px, py, w = p[0], p[1], p[-1]
        # Exact rational division and one round-half-toward-positive-infinity.
        sx = x + ((w + px) * width + w) // (2 * w)
        sy = y + ((w - py) * height + w) // (2 * w)
        point = (sx, sy)
        if depth:
            # Z/W is affine in divided screen coordinates. Quantize only
            # after clipping, leaving the rasterizer's depth range separate.
            point += ((2 * p[2] * 0xFFFFFFFF + w) // (2 * w),)
        if color:
            # Divide the rational weighted attributes once, then quantize to
            # the existing RGBA8 screen record. No intermediate byte rounding.
            rgba = sum(((2 * p[3+i] + w) // (2*w)) << (8*i) for i in range(4))
            point += (rgba,)
        # When rounding collapses neighbouring XYs, retain the first vertex
        # and all its attributes, not a second point with an undefined edge.
        if not points or point[:2] != points[-1][:2]:
            points.append(point)
    if len(points) > 1 and points[0][:2] == points[-1][:2]:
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
