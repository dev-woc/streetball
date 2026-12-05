from pathlib import Path

import pytest

from streetball.classes import BALL, HOOP, PLAYER, class_map_for
from streetball.importer import convert_labels


def test_coco_map_drops_other_classes() -> None:
    assert class_map_for({0: "person", 2: "car", 32: "sports ball"}) == {0: PLAYER, 32: BALL}


def test_ebard_names() -> None:
    names = {0: "basketball", 1: "hoop", 2: "player", 3: "referee"}
    assert class_map_for(names) == {0: BALL, 1: HOOP, 2: PLAYER, 3: PLAYER}


def test_unrelated_model_raises() -> None:
    with pytest.raises(ValueError):
        class_map_for({0: "cat"})


def test_convert_labels(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n3 0.2 0.2 0.1 0.3\n9 0.1 0.1 0.1 0.1\n")
    counts = convert_labels(src, tmp_path / "dst", ["basketball", "hoop", "player", "referee"])
    assert (tmp_path / "dst" / "a.txt").read_text().splitlines() == [
        "1 0.5 0.5 0.1 0.1",
        "0 0.2 0.2 0.1 0.3",
    ]
    assert counts == {"ball": 1, "player": 1}
