"""Read a Hikvision face-capture event the way cameras actually send it.

Three shapes reach us with the same event inside:

* the camera's own multipart post, where the event is the ``faceCapture`` form
  field and the pictures are separate parts named after their ``pId``;
* the hikvision-forwarder envelope, where the event sits in
  ``form_fields.faceCapture`` and the face picture in ``image_base64``;
* the bare event posted as JSON.
"""

from __future__ import annotations

import json
import re
from typing import Any

# HostAI accepts a track id only in this alphabet and up to 111 characters.
_NOT_TRACK = re.compile(r"[^a-z0-9-]+")
TRACK_MAX_CHARS = 111
FACE_SUFFIX = "-face"


def clean_track(value: Any) -> str:
    """Lower-case id of letters, digits and dashes that HostAI accepts as a track."""
    return _NOT_TRACK.sub("", str(value or "").lower()).strip("-")[:TRACK_MAX_CHARS]


def _as_event(value: Any) -> dict[str, Any] | None:
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, str):
        if not value.strip().startswith("{"):
            return None
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None
    if value.get("eventType") == "faceCapture" or isinstance(value.get("faceCapture"), list):
        return value
    return None


def face_event(payload: dict[str, Any]) -> dict[str, Any] | None:
    """The face-capture event inside a parsed request, or None when there is none."""
    if not isinstance(payload, dict):
        return None
    fields = payload.get("form_fields")
    if isinstance(fields, dict):
        nested = _as_event(fields.get("faceCapture"))
        if nested is not None:
            return nested
    files = payload.get("_files")
    part = files.get("faceCapture") if isinstance(files, dict) else None
    if isinstance(part, dict):
        nested = _as_event(part.get("content"))
        if nested is not None:
            return nested
    if isinstance(payload.get("faceCapture"), list):
        return payload
    return _as_event(payload.get("faceCapture"))


def _first_capture(event: dict[str, Any]) -> dict[str, Any]:
    captures = event.get("faceCapture")
    if isinstance(captures, list) and captures and isinstance(captures[0], dict):
        return captures[0]
    return {}


def _first_face(event: dict[str, Any]) -> dict[str, Any]:
    faces = _first_capture(event).get("faces")
    if isinstance(faces, list) and faces and isinstance(faces[0], dict):
        return faces[0]
    return {}


def face_picture_ids(event: dict[str, Any] | None) -> set[str]:
    """Ids of the face crops. The camera names each picture part after its id."""
    ids: set[str] = set()
    captures = (event or {}).get("faceCapture")
    for capture in captures if isinstance(captures, list) else []:
        faces = capture.get("faces") if isinstance(capture, dict) else None
        for face in faces if isinstance(faces, list) else []:
            if isinstance(face, dict):
                ids.add(clean_track(face.get("pId")))
    ids.discard("")
    return ids


def scene_picture_ids(event: dict[str, Any] | None) -> set[str]:
    """Ids of the wide scene pictures that come along with the face crops."""
    ids: set[str] = set()
    captures = (event or {}).get("faceCapture")
    for capture in captures if isinstance(captures, list) else []:
        attrs = capture.get("targetAttrs") if isinstance(capture, dict) else None
        if isinstance(attrs, dict):
            ids.add(clean_track(attrs.get("pId")))
    ids.discard("")
    return ids


def picture_id(filename: Any) -> str:
    """``2026…Puzc4K.jpg`` → the id the event uses for that picture."""
    name = str(filename or "").rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return clean_track(stem)


def is_face_picture(filename: Any, event: dict[str, Any] | None) -> bool:
    name = str(filename or "").lower()
    return "face" in name or picture_id(filename) in face_picture_ids(event)


def track_id(event: dict[str, Any] | None, *, face_picture: bool) -> str:
    """Stable id of one capture, so a repeated post is the same arrival downstream.

    A face crop gets the ``-face`` ending HostAI Admin used for the same capture.
    """
    if not event:
        return ""
    capture = _first_capture(event)
    face = _first_face(event)
    base = clean_track(capture.get("uid")) or clean_track(face.get("pId")) or clean_track(face.get("faceId"))
    if not base:
        return ""
    if not face_picture:
        return base
    return f"{base[: TRACK_MAX_CHARS - len(FACE_SUFFIX)]}{FACE_SUFFIX}"


def camera_face_id(event: dict[str, Any] | None) -> str:
    """The number the camera gives one tracked face. Recognition does not use it."""
    raw = _first_face(event or {}).get("faceId")
    if raw is None or isinstance(raw, bool):
        return ""
    return str(raw).strip()
