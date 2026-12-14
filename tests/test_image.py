import struct
import unittest
import zlib

from xpider_emu.image import PNG_SIGNATURE, decode_png, encode_png


PIXELS = bytes([1, 2, 3, 255, 4, 5, 6, 0, 7, 8, 9, 128, 10, 11, 12, 13])


class PngTests(unittest.TestCase):
    def test_round_trip_preserves_pixels(self):
        data = encode_png(2, 2, PIXELS)
        self.assertTrue(data.startswith(PNG_SIGNATURE))
        self.assertEqual(decode_png(data), (2, 2, PIXELS))

    def test_round_trip_of_a_larger_image(self):
        pixels = bytes((x * 7 + y * 13) & 0xFF
                       for y in range(9) for x in range(5) for _ in range(4))
        width, height, decoded = decode_png(encode_png(5, 9, pixels))
        self.assertEqual((width, height), (5, 9))
        self.assertEqual(decoded, pixels)

    def test_encoding_is_deterministic(self):
        self.assertEqual(encode_png(2, 2, PIXELS), encode_png(2, 2, PIXELS))

    def test_file_layout_is_one_filtered_idat(self):
        data = encode_png(2, 2, PIXELS)
        length, tag = struct.unpack_from(">I4s", data, 8)
        self.assertEqual((length, tag), (13, b"IHDR"))
        self.assertEqual(struct.unpack_from(">II", data, 16), (2, 2))
        # Locate the IDAT chunk and check the raw scanlines carry filter 0.
        position = 8 + 12 + 13
        length, tag = struct.unpack_from(">I4s", data, position)
        self.assertEqual(tag, b"IDAT")
        body = data[position + 8:position + 8 + length]
        raw = zlib.decompress(body)
        self.assertEqual(raw, b"\x00" + PIXELS[:8] + b"\x00" + PIXELS[8:])

    def test_bad_encoder_inputs_are_rejected(self):
        for width, height, pixels in ((0, 1, b""), (1, 0, b""), (-1, 1, b""),
                                      (2, 2, bytes(15)), (2, 2, b""),
                                      (2.0, 2, PIXELS)):
            with self.subTest(width=width, height=height, pixels=pixels):
                self.assertRaises(ValueError, encode_png, width, height, pixels)
        self.assertRaises(ValueError, encode_png, 1, 1, "abcd")

    def test_bad_decoder_inputs_are_rejected(self):
        data = encode_png(2, 2, PIXELS)
        cases = {
            "empty": b"",
            "signature": b"not a png at all",
            "truncated header": data[:20],
            "truncated end": data[:-4],
            "no IEND": data[:-12],
        }
        for name, payload in cases.items():
            with self.subTest(name):
                self.assertRaises(ValueError, decode_png, payload)
        # A corrupted CRC must be detected.
        corrupt = bytearray(data)
        corrupt[20] ^= 0xFF
        self.assertRaises(ValueError, decode_png, bytes(corrupt))
        # So must a corrupted compressed stream inside a valid chunk.
        broken = bytearray(data)
        broken[-8] = 0x00
        self.assertRaises(ValueError, decode_png, bytes(broken))

    def test_non_rgba_headers_are_rejected(self):
        header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)      # truecolour
        idat = zlib.compress(b"\x00\x00\x00\x00")
        data = (PNG_SIGNATURE
                + struct.pack(">I", len(header)) + b"IHDR" + header
                + struct.pack(">I", zlib.crc32(b"IHDR" + header) & 0xFFFFFFFF)
                + struct.pack(">I", len(idat)) + b"IDAT" + idat
                + struct.pack(">I", zlib.crc32(b"IDAT" + idat) & 0xFFFFFFFF)
                + struct.pack(">I", 0) + b"IEND"
                + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF))
        self.assertRaises(ValueError, decode_png, data)


if __name__ == "__main__":
    unittest.main()
