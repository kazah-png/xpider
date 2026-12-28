"""Value-level IEEE binary16 conversions shared across CPU and GPU."""


def half_to_single(source: int) -> int:
    """Expand one IEEE binary16 lane exactly, quieting NaN payloads."""
    sign = (source & 0x8000) << 16
    exponent = (source >> 10) & 31
    fraction = source & 1023
    if exponent == 31:
        return sign | 0x7F800000 | (fraction << 13) | (0x400000 if fraction else 0)
    if exponent:
        return sign | ((exponent + 112) << 23) | (fraction << 13)
    if not fraction:
        return sign
    # Every nonzero binary16 subnormal normalizes exactly in binary32.
    top = fraction.bit_length() - 1
    return sign | ((top + 103) << 23) | ((fraction ^ (1 << top)) << (23 - top))


def single_to_half(source: int, mode: int) -> int:
    """Narrow one binary32 bit pattern with a single explicit rounding.

    Modes: 0 nearest even, 1 down, 2 up, 3 toward zero. These are
    internal numeric helper values, not the encoding of GPU MODE.
    """
    sign = (source >> 16) & 0x8000
    exponent = (source >> 23) & 255
    fraction = source & 0x7FFFFF
    if exponent == 255:
        return sign | 0x7C00 | ((fraction >> 13) | 0x200 if fraction else 0)
    if exponent == 0 and not fraction:
        return sign
    away = (mode == 1 and bool(sign)) or (mode == 2 and not sign)
    if exponent >= 143:
        return sign | (0x7C00 if mode == 0 or away else 0x7BFF)
    mantissa = fraction | (0x800000 if exponent else 0)
    if exponent >= 113:
        shift, base = 13, (exponent - 113) << 10
    else:
        # One half subnormal unit equals 2**-24. Float subnormals
        # share the effective exponent of the smallest normal.
        shift, base = 126 - max(exponent, 1), 0
    whole, remainder = divmod(mantissa, 1 << shift)
    if remainder:
        halfway = 1 << (shift - 1)
        if away or (mode == 0 and (remainder > halfway or
                                   (remainder == halfway and whole & 1))):
            whole += 1
    return sign | (base + whole)
