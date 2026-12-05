"""Project class schema and mappings from other models' and datasets' class names."""

from __future__ import annotations

PLAYER, BALL, HOOP = 0, 1, 2
NAMES: dict[int, str] = {PLAYER: "player", BALL: "ball", HOOP: "hoop"}

# Names used by COCO and public basketball datasets. Pickup games have no referees,
# so anyone on court counts as a player. COCO has no hoop class at all.
ALIASES: dict[str, int] = {
    "player": PLAYER,
    "person": PLAYER,
    "referee": PLAYER,
    "ball": BALL,
    "basketball": BALL,
    "sports ball": BALL,
    "hoop": HOOP,
    "rim": HOOP,
}


def class_map_for(names: dict[int, str]) -> dict[int, int]:
    """Map a model's or dataset's class ids to project ids; unknown classes are dropped."""
    out = {i: ALIASES[n.lower()] for i, n in names.items() if n.lower() in ALIASES}
    if not out:
        raise ValueError(f"no classes map to {sorted(NAMES.values())}: {names}")
    return out
