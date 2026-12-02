import unittest

from app.main import _device_id_from_payload
from app.tenants import looks_like_capture_event_id


class DeviceIdFromPayloadTest(unittest.TestCase):
    def test_rejects_capture_event_ids(self) -> None:
        self.assertTrue(looks_like_capture_event_id("20261102142726689000cINZiQGUdZHg"))
        self.assertFalse(looks_like_capture_event_id("DS-2CD2347G2"))
        self.assertFalse(looks_like_capture_event_id("7G0A95CPLA87C3D"))

    def test_hikvision_face_capture_device_id(self) -> None:
        payload = {
            "faceCapture": {
                "ipAddress": "192.168.1.64",
                "macAddress": "01:17:24:45:D9:F4",
                "channelID": 1,
                "eventType": "faceCapture",
                "channelName": "Entrance",
                "deviceID": "DS-2CD2347G2-ABC123",
                "faceCapture": [
                    {
                        "uid": "20261102142726689000cINZiQGUdZHg",
                        "targetAttrs": {
                            "deviceId": "ee3c4000-a22d-11b4-8334-5803fb77894c",
                            "contentID": "backgroundImage",
                            "pId": "F4F665D6A18E41308CE9934DCDDD1111",
                        },
                    }
                ],
            },
            "_files": {
                "backgroundImage": {
                    "filename": "20261102142726689000cINZiQGUdZHg.jpg",
                    "content": b"\xff\xd8\xff",
                },
                "faceImage": {
                    "filename": "20261102142726689000cINZiQGUdZHg_face.jpg",
                    "content": b"\xff\xd8\xff",
                },
            },
        }
        device_id, field = _device_id_from_payload(payload)
        self.assertEqual(device_id, "DS-2CD2347G2-ABC123")
        self.assertTrue(field.endswith("deviceID"), field)

    def test_face_capture_json_string_and_nested_target(self) -> None:
        payload = {
            "faceCapture": (
                '{"eventType":"faceCapture","faceCapture":[{"targetAttrs":'
                '{"deviceId":"cam-serial-77","pId":"2026110214242893800FVrW4FFCn0gqd"}}]}'
            ),
            "_files": {
                "faceImage": {
                    "filename": "2026110214242893800FVrW4FFCn0gqd.jpg",
                    "content": b"\xff\xd8\xff",
                }
            },
        }
        device_id, field = _device_id_from_payload(payload)
        self.assertEqual(device_id, "cam-serial-77")
        self.assertIn("deviceId", field)

    def test_imou_did_preferred(self) -> None:
        device_id, field = _device_id_from_payload(
            {"did": "7G0A95CPLA87C3D", "alarmId": "2026110214242893800FVrW4FFCn0gqd"}
        )
        self.assertEqual(device_id, "7G0A95CPLA87C3D")
        self.assertEqual(field, "payload.did")

    def test_filename_stem_not_used(self) -> None:
        payload = {
            "faceCapture": {"eventType": "faceCapture", "channelID": 1},
            "_files": {
                "faceImage": {
                    "filename": "20261102142726689000cINZiQGUdZHg.jpg",
                    "content": b"\xff\xd8\xff",
                }
            },
        }
        device_id, field = _device_id_from_payload(payload)
        self.assertEqual(device_id, "")
        self.assertEqual(field, "")

    def test_fallback_mac_when_no_device_id(self) -> None:
        payload = {
            "faceCapture": {
                "macAddress": "aa:bb:cc:dd:ee:ff",
                "ipAddress": "10.0.0.8",
                "faceCapture": [{"uid": "20261102142726689000cINZiQGUdZHg"}],
            }
        }
        device_id, field = _device_id_from_payload(payload)
        self.assertEqual(device_id, "aa:bb:cc:dd:ee:ff")
        self.assertTrue(field.endswith("macAddress"), field)

    def test_region_entrance_mac_from_smart_event(self) -> None:
        payload = {
            "regionEntrance": (
                '{"ipAddress":"192.168.100.235","macAddress":"d4:e8:53:8c:f1:c5",'
                '"channelID":1,"eventType":"regionEntrance","eventState":"active"}'
            ),
            "_files": {
                "regionEnterImage": {
                    "filename": "region.jpg",
                    "content": b"\xff\xd8\xff",
                }
            },
        }
        device_id, field = _device_id_from_payload(payload)
        self.assertEqual(device_id, "d4:e8:53:8c:f1:c5")
        self.assertIn("macAddress", field)

    def test_linedetection_mac_from_smart_event(self) -> None:
        payload = {
            "linedetection": {
                "macAddress": "d4:e8:53:8c:f1:c5",
                "eventType": "linedetection",
                "ipAddress": "192.168.100.235",
            },
            "_files": {
                "lineCrossImage": {
                    "filename": "line.jpg",
                    "content": b"\xff\xd8\xff",
                }
            },
        }
        device_id, field = _device_id_from_payload(payload)
        self.assertEqual(device_id, "d4:e8:53:8c:f1:c5")
        self.assertIn("macAddress", field)

    def test_region_entrance_xml_mac(self) -> None:
        payload = {
            "regionEntrance": (
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<EventNotificationAlert>"
                "<ipAddress>192.168.100.235</ipAddress>"
                "<macAddress>d4:e8:53:8c:f1:c5</macAddress>"
                "<eventType>regionEntrance</eventType>"
                "<channelID>1</channelID>"
                "</EventNotificationAlert>"
            ),
            "_files": {
                "regionEnterImage": {
                    "filename": "region.jpg",
                    "content": b"\xff\xd8\xff",
                }
            },
        }
        device_id, field = _device_id_from_payload(payload)
        self.assertEqual(device_id, "d4:e8:53:8c:f1:c5")
        self.assertIn("macAddress", field)


if __name__ == "__main__":
    unittest.main()
