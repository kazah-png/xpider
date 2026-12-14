"""Encode and decode the 16-bit PCM WAV files this project writes.

The synthetic audio device captures interleaved little-endian samples, so the
writer only needs the canonical 44-byte RIFF header. The decoder reads it back
for tests and for comparing captures; it accepts exactly what the writer
produces (PCM, 16-bit, any channel count from 1 to 8).
"""

import struct

WAV_HEADER_BYTES = 44
_PCM_FORMAT = 1
_BITS_PER_SAMPLE = 16


def _validate(pcm: bytes, sample_rate: int, channels: int) -> None:
    if not isinstance(pcm, (bytes, bytearray, memoryview)):
        raise ValueError("PCM data must be bytes")
    if not isinstance(sample_rate, int) or not 0 < sample_rate <= 0xFFFFFFFF:
        raise ValueError("sample rate must be a positive integer")
    if not isinstance(channels, int) or not 0 < channels <= 8:
        raise ValueError("channel count must be between 1 and 8")
    block = channels * _BITS_PER_SAMPLE // 8
    if len(pcm) % block:
        raise ValueError("PCM data must be a whole number of frames")


def encode_wav(pcm: bytes, sample_rate: int, channels: int) -> bytes:
    """Return a RIFF/WAVE file with interleaved 16-bit little-endian samples."""
    _validate(pcm, sample_rate, channels)
    data = bytes(pcm)
    block = channels * _BITS_PER_SAMPLE // 8
    byte_rate = sample_rate * block
    header = struct.pack("<4sI4s4sIHHIIHH4sI",
                         b"RIFF", 36 + len(data), b"WAVE",
                         b"fmt ", 16, _PCM_FORMAT, channels, sample_rate,
                         byte_rate, block, _BITS_PER_SAMPLE,
                         b"data", len(data))
    return header + data


def decode_wav(data: bytes):
    """Decode a WAV written by :func:`encode_wav` into a tuple.

    Returns ``(sample_rate, channels, pcm)`` and raises ``ValueError`` for
    other containers, formats, bit depths or truncated files.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("WAV data must be bytes")
    data = bytes(data)
    if len(data) < WAV_HEADER_BYTES:
        raise ValueError("truncated WAV header")
    (riff, riff_size, wave, fmt_tag, fmt_size, fmt_format, channels, sample_rate,
     _byte_rate, _block_align, bits, data_tag,
     data_size) = struct.unpack_from("<4sI4s4sIHHIIHH4sI", data)
    if riff != b"RIFF" or wave != b"WAVE" or fmt_tag != b"fmt " or data_tag != b"data":
        raise ValueError("not a canonical RIFF/WAVE file")
    if fmt_size != 16 or fmt_format != _PCM_FORMAT or bits != _BITS_PER_SAMPLE:
        raise ValueError("only 16-bit PCM WAV files are supported")
    if not 0 < channels <= 8:
        raise ValueError("bad WAV channel count")
    if riff_size != 36 + data_size:
        raise ValueError("inconsistent WAV sizes")
    if len(data) < WAV_HEADER_BYTES + data_size:
        raise ValueError("truncated WAV sample data")
    return sample_rate, channels, data[WAV_HEADER_BYTES:WAV_HEADER_BYTES + data_size]
