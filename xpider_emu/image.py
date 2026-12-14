"""Encode and decode the 8-bit RGBA PNGs this project writes.

The synthetic GPU renders into a deterministic framebuffer, so presenting it
must be deterministic too: :func:`encode_png` always emits a single ``IDAT``
chunk compressed at zlib level 9 with filter type 0 on every scanline, which
makes two identical frames produce identical files.

Only colour type 6 (8-bit RGBA) without interlacing is supported. The decoder
reads back exactly what the encoder writes, which is enough to test frames and
to compare them without third-party packages; it is not a general PNG reader.
"""

import struct
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_BIT_DEPTH = 8
_COLOR_TYPE_RGBA = 6
_CHANNELS = 4
_MAX_DIMENSION = 0x7FFFFFFF


def _chunk(tag: bytes, payload: bytes) -> bytes:
    return (struct.pack(">I", len(payload)) + tag + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))


def encode_png(width: int, height: int, pixels: bytes) -> bytes:
    """Return an 8-bit RGBA PNG for ``width * height * 4`` bytes of pixels.

    Pixels are top-down rows of R, G, B, A bytes, which is the order the
    synthetic framebuffer uses in video memory.
    """
    if not isinstance(width, int) or not isinstance(height, int):
        raise ValueError("PNG dimensions must be integers")
    if not (0 < width <= _MAX_DIMENSION and 0 < height <= _MAX_DIMENSION):
        raise ValueError("PNG dimensions must be positive")
    if not isinstance(pixels, (bytes, bytearray, memoryview)):
        raise ValueError("PNG pixels must be bytes")
    expected = width * height * _CHANNELS
    if len(pixels) != expected:
        raise ValueError(f"expected {expected} bytes of RGBA pixels, "
                         f"got {len(pixels)}")
    stride = width * _CHANNELS
    raw = bytearray()
    for row in range(height):
        raw.append(0)                    # filter type 0 (None) on every row
        raw += pixels[row * stride:(row + 1) * stride]
    header = struct.pack(">IIBBBBB", width, height, _BIT_DEPTH,
                         _COLOR_TYPE_RGBA, 0, 0, 0)
    return (PNG_SIGNATURE
            + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + _chunk(b"IEND", b""))


def decode_png(data: bytes):
    """Decode a PNG written by :func:`encode_png` into ``(width, height, rgba)``.

    Raises ``ValueError`` for other colour types, a different bit depth,
    interlacing, unknown critical chunks, corrupted CRCs and truncated files.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("PNG data must be bytes")
    data = bytes(data)
    if data[:8] != PNG_SIGNATURE:
        raise ValueError("not a PNG file")
    position = 8
    header = None
    compressed = bytearray()
    seen_end = False
    while position < len(data):
        if position + 8 > len(data):
            raise ValueError("truncated PNG chunk header")
        length, tag = struct.unpack_from(">I4s", data, position)
        body_start = position + 8
        body_end = body_start + length
        if body_end + 4 > len(data):
            raise ValueError("truncated PNG chunk")
        body = data[body_start:body_end]
        if struct.unpack_from(">I", data, body_end)[0] != (
                zlib.crc32(tag + body) & 0xFFFFFFFF):
            raise ValueError("bad PNG chunk CRC")
        position = body_end + 4
        if tag == b"IHDR":
            if header is not None or length != 13:
                raise ValueError("bad PNG header")
            header = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            compressed += body
        elif tag == b"IEND":
            seen_end = True
            break
        elif tag[:1].isupper():
            raise ValueError(f"unsupported critical PNG chunk {tag!r}")
    if header is None or not seen_end:
        raise ValueError("incomplete PNG file")
    width, height, depth, colour, compression, filtering, interlace = header
    if depth != _BIT_DEPTH or colour != _COLOR_TYPE_RGBA:
        raise ValueError("only 8-bit RGBA PNGs are supported")
    if compression != 0 or filtering != 0 or interlace != 0:
        raise ValueError("unsupported PNG compression, filter or interlace method")
    if not (0 < width <= _MAX_DIMENSION and 0 < height <= _MAX_DIMENSION):
        raise ValueError("bad PNG dimensions")
    try:
        raw = zlib.decompress(bytes(compressed))
    except zlib.error as exc:
        raise ValueError("corrupt PNG image data") from exc
    stride = width * _CHANNELS
    if len(raw) != height * (stride + 1):
        raise ValueError("unexpected PNG image size")
    pixels = bytearray()
    for row in range(height):
        start = row * (stride + 1)
        if raw[start] != 0:
            raise ValueError("unsupported PNG filter type")
        pixels += raw[start + 1:start + 1 + stride]
    return width, height, bytes(pixels)
