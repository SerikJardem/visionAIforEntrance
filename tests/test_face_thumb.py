import base64
import unittest

import numpy as np

from app.camera_webhook import _extract_image_bytes
from app.face_thumb import age_to_range, encode_face_thumb, face_quality_score, gender_from_face


class _FakeFace:
    def __init__(self, *, sex=None, gender=None, age=None):
        self.sex = sex
        self.gender = gender
        self.age = age


class FaceThumbTest(unittest.TestCase):
    def test_quality_prefers_sharper_larger(self) -> None:
        weak = face_quality_score(0.5, 40, 10)
        strong = face_quality_score(0.9, 120, 80)
        self.assertGreater(strong, weak)

    def test_age_buckets(self) -> None:
        self.assertEqual(age_to_range(22), "18-25")
        self.assertEqual(age_to_range(30), "26-35")
        self.assertEqual(age_to_range(40), "36-45")
        self.assertEqual(age_to_range(50), "46-55")
        self.assertEqual(age_to_range(70), "56+")
        self.assertEqual(age_to_range(None), "")

    def test_gender_from_face(self) -> None:
        self.assertEqual(gender_from_face(_FakeFace(sex="M")), "male")
        self.assertEqual(gender_from_face(_FakeFace(sex="F")), "female")
        self.assertEqual(gender_from_face(_FakeFace(gender=1)), "male")
        self.assertEqual(gender_from_face(_FakeFace(gender=0)), "female")

    def test_encode_face_thumb_fits_cap(self) -> None:
        import cv2

        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.assertTrue(ok)
        raw = bytes(buf)
        # Noisy full frame exceeds the dashboard thumb cap.
        self.assertGreater(len(base64.b64encode(raw)), 60000)
        thumb = encode_face_thumb(raw, [600, 200, 1000, 700], max_b64=60000)
        self.assertIsNotNone(thumb)
        self.assertLessEqual(len(base64.b64encode(thumb or b"")), 60000)

    def test_multipart_prefers_face_image(self) -> None:
        payload = {
            "_files": {
                "backgroundImage": {
                    "filename": "scene.jpg",
                    "content": b"\xff\xd8\xff\xe0SCENE",
                },
                "faceImage": {
                    "filename": "face.jpg",
                    "content": b"\xff\xd8\xff\xe0FACE!",
                },
            }
        }
        data, fname, source = _extract_image_bytes(payload)
        self.assertIn(b"FACE", data or b"")
        self.assertEqual(fname, "face.jpg")
        self.assertIn("faceImage", source)


if __name__ == "__main__":
    unittest.main()
