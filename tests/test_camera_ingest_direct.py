"""Cameras that used to post through HostAI Admin now post to Vision directly.

The two events below are copied from requests HostAI Admin received on
21 Nov 2026 (its inbox rows 101977 and 102005), with the pictures replaced by
stubs: the Estet camera's own multipart post, and the envelope the Shishka
forwarder sends. Admin stored the picture file names but not the multipart
field names, so the tests cover several ways the camera may name the parts.
"""

import asyncio
import base64
import json
import unittest
from typing import Any
from unittest import mock

from starlette.requests import Request

from app import camera_webhook, hikvision_event, main
from app.hostai_arrival_bridge import _safe_track

FACE_JPEG = b"\xff\xd8\xff\xdb" + b"FACE" * 60 + b"\xff\xd9"
SCENE_JPEG = b"\xff\xd8\xff\xdb" + b"SCENE" * 400 + b"\xff\xd9"

ESTET_FACE_PID = "2026112101255333400qKdS4W6Puzc4K"
ESTET_SCENE_PID = "2026112101255333400GfhqtsK1rkZQ0"
ESTET_EVENT = {
    "ipAddress": "192.168.88.243",
    "portNo": 443,
    "protocol": "HTTPS",
    "macAddress": "24:48:45:48:77:37",
    "channelID": 1,
    "dateTime": "2026-11-21T01:25:50+05:00",
    "activePostCount": 1,
    "isDataRetransmission": False,
    "eventType": "faceCapture",
    "eventState": "active",
    "eventDescription": "faceCapture",
    "channelName": "DS-2CD2347G2H-LIU(FN8841702)",
    "faceCapture": [
        {
            "targetAttrs": {
                "deviceName": "IP CAMERA",
                "deviceChannel": 1,
                "deviceId": "55218000-eff9-11b4-8397-244845487737",
                "faceTime": "2026-11-21T01:25:50+05:00",
                "contentID": "backgroundImage",
                "pId": ESTET_SCENE_PID,
            },
            "faces": [
                {
                    "faceId": 51220,
                    "contentID": "faceImage",
                    "pId": ESTET_FACE_PID,
                    "stayDuration": 4000,
                    "faceScore": 25,
                    "captureEndMark": False,
                }
            ],
            "uid": "2026112101255333400OaZKMYopqMsLRheEEag9Ek1ci0nFAF70x9ZirLn1EEGI",
        }
    ],
}
# Admin named a capture by its uid in lower case, plus "-face" for a face crop.
ESTET_TRACK = "2026112101255333400oazkmyopqmslrheeeag9ek1ci0nfaf70x9zirln1eegi-face"

SHISHKA_FACE_PID = "2026112103273245300zdgPU3s85L3Y2"
SHISHKA_EVENT = {
    "ipAddress": "192.168.10.64",
    "macAddress": "24:48:45:99:c9:ad",
    "channelID": 1,
    "dateTime": "2026-11-21T03:27:30+05:00",
    "eventType": "faceCapture",
    "channelName": "Camera 01",
    "faceCapture": [
        {
            "targetAttrs": {
                "deviceName": "IP CAMERA",
                "deviceChannel": 1,
                "deviceId": "65adc000-40e9-11b5-83fe-24484599c9ad",
                "faceTime": "2026-11-21T03:27:30+05:00",
            },
            "faces": [
                {
                    "faceId": 62310,
                    "contentID": "faceImage",
                    "pId": SHISHKA_FACE_PID,
                    "captureEndMark": False,
                }
            ],
            "uid": "2026112103273245300q3ns3BF1u2OeTRFDx0m2qIO29vaDTb6l9nuSDdEh6GMZ",
        }
    ],
}
SHISHKA_ENVELOPE = {
    "source": "hikvision-forwarder",
    "camera_vendor": "hikvision",
    "device_id": "shisha_markova",
    "received_at": "2026-11-20T22:25:14Z",
    "client_ip": "192.168.10.64",
    "path": "/",
    "content_type": "multipart/form-data; boundary=boundary",
    "form_fields": {"faceCapture": json.dumps(SHISHKA_EVENT, indent="\t")},
    "filename": SHISHKA_FACE_PID,
    "image_base64": base64.b64encode(FACE_JPEG).decode("ascii"),
    "image_bytes": len(FACE_JPEG),
    "detection_type": "alarm",
    "message": "Hikvision alarm",
}
# The same rule applied to this capture's uid.
SHISHKA_TRACK = "2026112103273245300q3ns3bf1u2oetrfdx0m2qio29vadtb6l9nusddeh6gmz-face"

CONTENT_TYPE = "multipart/form-data; boundary=boundary"


def multipart(parts: list[tuple[str, str | None, str, bytes]]) -> bytes:
    """parts: (name, filename, content type, body)."""
    out = b""
    for name, filename, ctype, body in parts:
        disposition = f'form-data; name="{name}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        out += (
            b"--boundary\r\n"
            + f"Content-Disposition: {disposition}\r\n".encode()
            + f"Content-Type: {ctype}\r\n".encode()
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
            + b"\r\n"
        )
    return out + b"--boundary--\r\n"


def estet_post(
    *,
    face_name: str = ESTET_FACE_PID,
    scene_name: str = ESTET_SCENE_PID,
    scene_first: bool = False,
    event_filename: str | None = None,
) -> bytes:
    event = ("faceCapture", event_filename, "application/json", json.dumps(ESTET_EVENT, indent="\t").encode())
    face = (face_name, f"{ESTET_FACE_PID}.jpg", "image/jpeg", FACE_JPEG)
    scene = (scene_name, f"{ESTET_SCENE_PID}.jpg", "image/jpeg", SCENE_JPEG)
    pictures = [scene, face] if scene_first else [face, scene]
    return multipart([event, *pictures])


def parse(body: bytes, content_type: str) -> dict[str, Any]:
    return camera_webhook._parse_event(
        {
            "headers": {"content-type": content_type},
            "body": base64.b64encode(body).decode("ascii"),
            "isBase64Encoded": True,
            "queryStringParameters": None,
        }
    )


class EstetCameraPostTest(unittest.TestCase):
    """The camera sends the face crop and the wide scene in one post."""

    def assert_face_chosen(self, body: bytes) -> None:
        payload = parse(body, CONTENT_TYPE)
        image, filename, source, _debug = camera_webhook.extract_alarm_image(payload)
        self.assertEqual(image, FACE_JPEG, source)
        self.assertEqual(filename, f"{ESTET_FACE_PID}.jpg")

    def test_face_crop_chosen_when_parts_are_named_by_picture_id(self) -> None:
        self.assert_face_chosen(estet_post())

    def test_face_crop_chosen_when_scene_comes_first(self) -> None:
        self.assert_face_chosen(estet_post(scene_first=True))

    def test_face_crop_chosen_when_parts_are_named_by_content(self) -> None:
        self.assert_face_chosen(estet_post(face_name="faceImage", scene_name="backgroundImage", scene_first=True))

    def test_face_crop_chosen_when_both_parts_share_one_name(self) -> None:
        self.assert_face_chosen(estet_post(face_name="Picture", scene_name="Picture", scene_first=True))

    def test_event_sent_as_a_file_is_not_taken_for_the_picture(self) -> None:
        self.assert_face_chosen(estet_post(event_filename="faceCapture.json", scene_first=True))

    def test_device_and_track_match_what_admin_forwarded(self) -> None:
        payload = parse(estet_post(), CONTENT_TYPE)
        device_id, _field = main._device_id_from_payload(payload)
        self.assertEqual(device_id, "24:48:45:48:77:37")
        event = hikvision_event.face_event(payload)
        self.assertEqual(hikvision_event.camera_face_id(event), "51220")
        self.assertEqual(hikvision_event.track_id(event, face_picture=True), ESTET_TRACK)

    def test_event_as_file_still_gives_device_and_track(self) -> None:
        payload = parse(estet_post(event_filename="faceCapture.json"), CONTENT_TYPE)
        device_id, _field = main._device_id_from_payload(payload)
        self.assertEqual(device_id, "24:48:45:48:77:37")
        self.assertEqual(
            hikvision_event.track_id(hikvision_event.face_event(payload), face_picture=True),
            ESTET_TRACK,
        )


class ShishkaForwarderPostTest(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = parse(json.dumps(SHISHKA_ENVELOPE).encode(), "application/json")

    def test_picture_and_device(self) -> None:
        image, filename, source, _debug = camera_webhook.extract_alarm_image(self.payload)
        self.assertEqual(image, FACE_JPEG, source)
        self.assertEqual(filename, SHISHKA_FACE_PID)
        device_id, field = main._device_id_from_payload(self.payload)
        self.assertEqual((device_id, field), ("shisha_markova", "payload.device_id"))

    def test_track_matches_what_admin_forwarded(self) -> None:
        event = hikvision_event.face_event(self.payload)
        self.assertEqual(hikvision_event.camera_face_id(event), "62310")
        face = hikvision_event.is_face_picture(SHISHKA_FACE_PID, event)
        self.assertTrue(face)
        self.assertEqual(hikvision_event.track_id(event, face_picture=face), SHISHKA_TRACK)


class TrackIdTest(unittest.TestCase):
    def test_scene_only_capture_has_no_face_ending(self) -> None:
        event = hikvision_event.face_event({"faceCapture": json.dumps(ESTET_EVENT)})
        self.assertFalse(hikvision_event.is_face_picture(ESTET_SCENE_PID, event))
        self.assertEqual(
            hikvision_event.track_id(event, face_picture=False),
            ESTET_TRACK.removesuffix("-face"),
        )

    def test_falls_back_to_face_picture_id_then_face_id(self) -> None:
        event = json.loads(json.dumps(ESTET_EVENT))
        del event["faceCapture"][0]["uid"]
        self.assertEqual(hikvision_event.track_id(event, face_picture=False), ESTET_FACE_PID.lower())
        del event["faceCapture"][0]["faces"][0]["pId"]
        self.assertEqual(hikvision_event.track_id(event, face_picture=False), "51220")

    def test_no_event_no_track(self) -> None:
        self.assertIsNone(hikvision_event.face_event({"did": "7G0A95CPLA87C3D", "msgType": "human"}))
        self.assertEqual(hikvision_event.track_id(None, face_picture=True), "")

    def test_long_id_keeps_room_for_the_ending(self) -> None:
        event = {"faceCapture": [{"uid": "a" * 300}]}
        track = hikvision_event.track_id(event, face_picture=True)
        self.assertEqual(len(track), 111)
        self.assertTrue(track.endswith("-face"))

    def test_bridge_track_is_always_one_hostai_accepts(self) -> None:
        import re

        accepted = re.compile(r"[a-z0-9][a-z0-9-]{0,110}")
        for raw in (
            "2026112101255333400OaZKMYopqMsLRheEEag9Ek1ci0nFAF70x9ZirLn1EEGI",
            "Alarm_42.jpg",
            "-leading-and-trailing-",
            "x" * 400,
            "",
            "###",
        ):
            self.assertIsNotNone(accepted.fullmatch(_safe_track(raw)), raw)
        self.assertEqual(_safe_track("track-9"), "track-9")
        self.assertEqual(_safe_track(ESTET_TRACK), ESTET_TRACK)


def post(path: str, body: bytes, content_type: str) -> dict[str, Any]:
    """Run one camera post through the app's own handler."""
    sent = {"done": False}

    async def receive() -> dict[str, Any]:
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"content-type", content_type.encode()), (b"content-length", str(len(body)).encode())],
        "client": ("203.0.113.9", 4321),
        "server": ("testserver", 80),
        "scheme": "http",
        "app": main.app,
    }
    route = main.camera_ingest if path.startswith("/api/v1/camera-ingest") else main.face_ingest
    response = asyncio.run(route(Request(scope, receive)))
    return {"status": response.status_code, "json": json.loads(response.body)}


class CameraIngestAddressTest(unittest.TestCase):
    """POST /api/v1/camera-ingest recognizes the frame; it used to only acknowledge it."""

    def setUp(self) -> None:
        self.calls: list[dict[str, Any]] = []

        def fake_ingest(**kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            return {"ok": True, "action": "match", "user_id": "u-1", "venue_id": kwargs["venue_id"]}

        venues = {
            "shisha_markova": {"venue_id": "shishka-markova"},
            "24:48:45:48:77:37": {"venue_id": "hookahplace-estet-2"},
        }
        self.pending: list[tuple[str, str]] = []
        patches = [
            mock.patch.object(main, "_ingest", fake_ingest),
            mock.patch.object(main.tenants, "resolve_venue_for_device", lambda device: venues.get(device)),
            mock.patch.object(
                main.tenants,
                "touch_pending_device",
                lambda device, source="", path="": self.pending.append((device, path)),
            ),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_shishka_forwarder_post(self) -> None:
        got = post("/api/v1/camera-ingest", json.dumps(SHISHKA_ENVELOPE).encode(), "application/json")
        self.assertEqual(got["status"], 202)
        self.assertEqual(got["json"]["action"], "match")
        self.assertEqual(len(self.calls), 1)
        call = self.calls[0]
        self.assertEqual(call["venue_id"], "shishka-markova")
        self.assertEqual(call["image"], FACE_JPEG)
        self.assertEqual(call["external_event_id"], SHISHKA_TRACK)
        self.assertEqual(call["camera_id"], "shisha_markova")
        self.assertTrue(call["notify"])
        self.assertEqual(self.pending, [])

    def test_estet_camera_post(self) -> None:
        got = post("/api/v1/camera-ingest", estet_post(scene_first=True), CONTENT_TYPE)
        self.assertEqual(got["status"], 202)
        call = self.calls[0]
        self.assertEqual(call["venue_id"], "hookahplace-estet-2")
        self.assertEqual(call["image"], FACE_JPEG)
        self.assertEqual(call["external_event_id"], ESTET_TRACK)

    def test_same_capture_posted_twice_is_recognized_twice(self) -> None:
        body = json.dumps(SHISHKA_ENVELOPE).encode()
        first = post("/api/v1/camera-ingest", body, "application/json")
        second = post("/api/v1/camera-ingest", body, "application/json")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(first["json"]["action"], "match")
        self.assertEqual(second["status"], 202)
        self.assertEqual(second["json"]["action"], "match")

    def test_face_ingest_address_gives_the_same_result(self) -> None:
        post("/api/v1/face-ingest", json.dumps(SHISHKA_ENVELOPE).encode(), "application/json")
        self.assertEqual(self.calls[0]["external_event_id"], SHISHKA_TRACK)

    def test_unknown_device_waits_for_approval_and_is_not_recognized(self) -> None:
        envelope = {**SHISHKA_ENVELOPE, "device_id": "new_street_cam"}
        got = post("/api/v1/camera-ingest", json.dumps(envelope).encode(), "application/json")
        self.assertEqual(got["status"], 202)
        self.assertEqual(got["json"]["error"], "camera_not_mapped")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.pending, [("new_street_cam", "/api/v1/camera-ingest")])

    def test_edge_event_id_is_kept_when_the_post_has_one(self) -> None:
        envelope = {**SHISHKA_ENVELOPE, "alarmId": "edge-track-7"}
        post("/api/v1/camera-ingest", json.dumps(envelope).encode(), "application/json")
        self.assertEqual(self.calls[0]["external_event_id"], "edge-track-7")


if __name__ == "__main__":
    unittest.main()
