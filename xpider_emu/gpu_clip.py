"""Exact homogeneous clip-space primitive preparation for the synthetic GPU."""

from fractions import Fraction
from math import gcd, lcm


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


def clip_triangle_uv(vertices, *, minimum_w=None):
    """Clip XYZ/W/UV, interpolating signed UV in homogeneous edge space."""
    if minimum_w is not None:
        _check_guard(minimum_w)
    return _clip([(x, y, z, u, v, w) for x, y, z, w, u, v in vertices],
                 depth=True, minimum_w=minimum_w)


def clip_triangle_uv_rgba(vertices, *, minimum_w=None):
    """Clip UV and perspective RGBA attributes together in homogeneous space."""
    if minimum_w is not None:
        _check_guard(minimum_w)
    records = [(x, y, z, u, v, *(rgba >> shift & 255 for shift in (0, 8, 16, 24)), w)
               for x, y, z, w, u, v, rgba in vertices]
    return _clip(records, depth=True, minimum_w=minimum_w)


def clip_triangle_guarded_xyz(vertices, minimum_w):
    """Clip signed XYZ/W first against an explicit positive-W guard.

    The guard is in the input's fixed-point units. It is not a hardware
    near-plane descriptor or a projection of the singular W=0 plane.
    """
    _check_guard(minimum_w)
    return _clip(vertices, depth=True, minimum_w=minimum_w)


def clip_line_guarded_xyz(vertices, minimum_w):
    """Clip an ordered homogeneous segment without ever dividing by W."""
    return _clip_line(vertices, minimum_w)


def _clip_line(vertices, minimum_w):
    _check_guard(minimum_w)
    a, b = [tuple(Fraction(v) for v in point) for point in vertices]

    def distances(p):
        x, y, z, w = p[:4]
        return (w - minimum_w, w + x, w - x, w + y, w - y, z, w - z)

    lo, hi = Fraction(0), Fraction(1)
    for da, db in zip(distances(a), distances(b)):
        if da < 0 and db < 0:
            return ()
        if da < 0:
            lo = max(lo, da / (da - db))
        elif db < 0:
            hi = min(hi, da / (da - db))
        if lo > hi:
            return ()
    return tuple(tuple(u + t * (v - u) for u, v in zip(a, b)) for t in (lo, hi))


def screen_guarded_line_list(vertices, x, y, width, height, minimum_w):
    """Project the retained pair once; discard segments collapsed in XY."""
    points = [_project_xyz(p, x, y, width, height)
              for p in clip_line_guarded_xyz(vertices, minimum_w)]
    return points if len(points) == 2 and points[0][:2] != points[1][:2] else []


def _project_xyz(p, x, y, width, height):
    px, py, pz, w = p[:4]
    return (x + ((w + px) * width + w) // (2*w),
            y + ((w - py) * height + w) // (2*w),
            (2*pz*0xFFFFFFFF + w) // (2*w))


def screen_guarded_texture_line_list(vertices, x, y, width, height, minimum_w, *, tint=False):
    """Emit UV and optional perspective tint with exact relative endpoint W."""
    if tint:
        vertices = [(*p[:6], *(p[6] >> shift & 255 for shift in (0, 8, 16, 24)))
                    for p in vertices]
    segment = _clip_line(vertices, minimum_w)
    points = []
    for p in segment:
        point = (*_project_xyz(p, x, y, width, height),
                 (2*p[4]+1)//2, (2*p[5]+1)//2)
        if tint:
            point += (sum(((2*p[6+i]+1)//2) << (8*i) for i in range(4)),)
        points.append((*point, p[3]))
    if len(points) != 2 or points[0][:2] == points[1][:2]:
        return []
    return _encode_texture_primitives(points, tint=tint, group=2)


def screen_guarded_point(point, x, y, width, height, minimum_w, *, texture=False, tint=False):
    """Filter one signed homogeneous point, preserving all retained attributes."""
    _check_guard(minimum_w)
    px, py, pz, w = point[:4]
    if not (w >= minimum_w and -w <= px <= w and -w <= py <= w and 0 <= pz <= w):
        return []
    projected = _project_xyz(point, x, y, width, height)
    if texture:
        # A point has no edge interpolation or relative-weight restriction.
        # Its original positive W, UV and optional RGBA are exact.
        projected += (*point[4:6], w)
        if tint:
            projected += (point[6],)
    return [projected]


def _check_guard(minimum_w):
    if type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF:
        raise ValueError("invalid positive W guard")


def _clip(vertices, *, depth, minimum_w=None):
    poly = [tuple(Fraction(v) for v in point) for point in vertices]
    planes = [lambda p: p[-1] + p[0], lambda p: p[-1] - p[0],
              lambda p: p[-1] + p[1], lambda p: p[-1] - p[1]]
    if depth:
        planes.extend((lambda p: p[2], lambda p: p[-1] - p[2]))
    if minimum_w is not None:
        # No perspective division occurs while behind or on W=0.
        planes.insert(0, lambda p: p[-1] - minimum_w)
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


def screen_guarded_triangle_list(vertices, x, y, width, height, minimum_w):
    """Emit XY/D32 after the W guard and all six homogeneous clip planes."""
    return _screen_fan(clip_triangle_guarded_xyz(vertices, minimum_w),
                       x, y, width, height, depth=True)


def screen_color_triangle_list(vertices, x, y, width, height):
    """Emit the existing integer XY/D32/RGBA screen-affine record."""
    return _screen_fan(clip_triangle_rgba(vertices), x, y, width, height,
                       depth=True, color=True)


def screen_texture_triangle_list(vertices, x, y, width, height, *, minimum_w=None):
    """Emit XY/D32/UV and exact relative W in the existing u32 layout.

    Each surviving fan triangle gets a common scaling of its rational
    homogeneous weights. Perspective interpolation is invariant under that
    scaling. Reduce the three integers before checking their representability.
    Return None instead of silently rounding an unrepresentable weight ratio.
    """
    fan = _screen_fan(clip_triangle_uv(vertices, minimum_w=minimum_w),
                      x, y, width, height, depth=True, texture=True)
    return _encode_texture_primitives(fan, tint=False)


def screen_tinted_triangle_list(vertices, x, y, width, height, *, minimum_w=None):
    """Emit the existing perspective-textured XY/D32/UV/W/RGBA record."""
    fan = _screen_fan(clip_triangle_uv_rgba(vertices, minimum_w=minimum_w),
                      x, y, width, height, depth=True, texture=True, tint=True)
    return _encode_texture_primitives(fan, tint=True)


def _encode_texture_primitives(points, *, tint, group=3):
    result = []
    for at in range(0, len(points), group):
        primitive = points[at:at+group]
        weights = [p[-1] for p in primitive]
        denominator = lcm(*(w.denominator for w in weights))
        integers = [w.numerator * (denominator // w.denominator) for w in weights]
        divisor = gcd(*integers)
        reduced = [n // divisor for n in integers]
        if any(not 0 < w <= 0xFFFFFFFF for w in reduced):
            return None
        if tint:
            result.extend((*p[:5], w, p[5]) for p, w in zip(primitive, reduced))
        else:
            result.extend((*p[:-1], w) for p, w in zip(primitive, reduced))
    return result


def _screen_fan(polygon, x, y, width, height, *, depth, color=False, texture=False, tint=False):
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
        if texture:
            # UV is rounded only when emitting signed 1/256-texel units;
            # keep W rational until each surviving triangle is known.
            point += ((2*p[3]+1)//2, (2*p[4]+1)//2)
            if tint:
                # A perspective varying is interpolated directly in clip
                # space, unlike the C*W encoding of screen-affine color.
                rgba = sum(((2*p[5+i]+1)//2) << (8*i) for i in range(4))
                point += (rgba,)
            point += (w,)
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
