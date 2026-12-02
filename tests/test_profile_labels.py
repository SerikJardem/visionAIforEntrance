import sqlite3
import tempfile
from pathlib import Path

from app.profile_labels import apply_label_map, fold_latest_labels, labels_to_fill
from app.store import UserStore


def test_labels_fill_blank_and_keep_a_real_name() -> None:
    assert labels_to_fill(
        {"display_name": "", "comment": ""},
        name="СмороДИНА",
        comment="постоянная",
    ) == {"display_name": "СмороДИНА", "comment": "постоянная"}
    assert (
        labels_to_fill(
            {"display_name": "Жанель", "comment": "уже"},
            name="СмороДИНА",
            comment="другое",
        )
        == {}
    )
    assert labels_to_fill(
        {"display_name": "Сотрудник", "comment": ""},
        name="СмороДИНА",
    ) == {"display_name": "СмороДИНА"}


def test_fold_keeps_latest_non_empty_label() -> None:
    folded = fold_latest_labels(
        [
            {"guest_id": "a", "name": "Старое", "comment": ""},
            {"guest_id": "a", "name": "", "comment": "заметка"},
            {"guest_id": "a", "name": "СмороДИНА", "comment": ""},
            {"guest_id": "unregistered:x", "name": "нет", "comment": ""},
            {"guest_id": "b", "name": "слияние", "comment": "", "source_kind": "merge_review"},
        ]
    )
    assert folded == {"a": {"name": "СмороДИНА", "comment": "заметка"}}


def test_apply_writes_the_survivor_and_skips_a_missing_face() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "users.db")
        store = UserStore(backend="sqlite", sqlite_path=path)
        store.ensure_schema()
        venue = "hookahplace-estet-2"
        survivor = "fa93b37a-c501-5c94-a221-303ecf13b49c"
        loser = "6c40757d-a8fb-5cce-8909-db86ba37d4a1"
        store.upsert(venue, survivor, role="employee")
        store.upsert(venue, loser, role="visitor")
        con = sqlite3.connect(path)
        con.execute(
            "UPDATE users SET merged_into=? WHERE user_id=?",
            (survivor, loser),
        )
        con.commit()
        con.close()
        stats = apply_label_map(
            store,
            venue,
            {
                loser: {"name": "СмороДИНА", "comment": "у окна"},
                "missing-face": {"name": "Никто", "comment": ""},
            },
        )
        assert stats["labels_filled"] == 1
        assert stats["labels_no_profile"] == 1
        saved = store.get(venue, survivor)
        assert saved is not None
        assert saved["display_name"] == "СмороДИНА"
        assert saved["comment"] == "у окна"
        again = apply_label_map(
            store,
            venue,
            {loser: {"name": "Другое", "comment": "новая"}},
        )
        assert again["labels_kept"] == 1
        kept = store.get(venue, survivor)
        assert kept is not None
        assert kept["display_name"] == "СмороДИНА"
        assert kept["comment"] == "у окна"
