from typing import Any

import pytest

from redshift_lab.integration.arrange import arrange
from redshift_lab.integration.detect import Frame


def frame(**changes: Any) -> Frame:
    usual = {"path": "a", "name": "a", "kind": "light", "kind_source": "header", "filter": "H"}
    size = {"exposure": 600, "width": 4144, "height": 2822, "channels": 1, "binning": 2}
    return Frame(**{**usual, **size, **changes})


FLAT = frame(kind="flat", exposure=8)
DARK = frame(kind="dark", exposure=8)


def test_dark_like_the_flats_is_a_dark_flat() -> None:
    result = arrange([frame(), FLAT, DARK])
    assert (result.placements[2].kind, result.placements[2].matches_flats) == ("dark_flat", True)
    assert [(w.type, w.exposure) for w in result.warnings] == [("no_dark", 600)]


@pytest.mark.parametrize(
    "frames",
    [
        [frame(), frame(exposure=8), FLAT, DARK],
        [FLAT, DARK],
        [frame(), FLAT, DARK.model_copy(update={"kind_source": "user"})],
        [frame(), FLAT, frame(kind="dark")],
    ],
)
def test_dark_stays(frames: list[Frame]) -> None:
    last = arrange(frames).placements[-1]
    assert (last.kind, last.matches_flats) == ("dark", False)


def test_odd_one_out_is_flagged() -> None:
    odd = frame(width=8288, height=5644, binning=1)
    result = arrange([frame(), odd, frame(), frame(), frame(kind="flat", channels=3)])
    assert [p.problems for p in result.placements] == [
        [],
        ["size", "binning"],
        [],
        [],
        ["channels"],
    ]


def test_unknown_binning_is_not_a_problem() -> None:
    result = arrange([frame(binning=None), frame(binning=None), frame(), DARK])
    assert not any(p.problems for p in result.placements)


def test_reference_without_lights() -> None:
    small = frame(kind="flat", width=100)
    assert [p.problems for p in arrange([small, FLAT, FLAT]).placements] == [["size"], [], []]


def test_flagged_and_unreadable_files_do_not_count() -> None:
    broken = Frame(path="b", name="b", error="cut short")
    result = arrange([frame(), frame(kind="flat", width=100), broken])
    assert result.placements[2].problems == ["unreadable"]
    assert ("no_flat", "H") in [(w.type, w.filter) for w in result.warnings]


def test_warnings_are_listed_once() -> None:
    result = arrange([*[frame()] * 5, frame(kind="dark", exposure=600.004)])
    assert [(w.type, w.filter) for w in result.warnings] == [("no_flat", "H")]


def test_nothing_to_arrange() -> None:
    assert arrange([]).placements == []


NINA = "H_2025-08-{}_04-18-18_BIN_2x2_-12.00c_g125_600.00s_0011.fits"


def notes(*names: str, **changes: Any) -> list[list[str]]:
    return [p.notes for p in arrange([frame(name=n, **changes) for n in names]).placements]


def test_a_name_or_file_type_unlike_the_others_is_noted() -> None:
    usual = [NINA.format(day) for day in (25, 26, 27)]
    odd = ["test.fits", NINA.format(28).replace(".fits", ".xisf"), "test.xisf"]
    assert notes(*usual, *usual, *odd) == [[]] * 6 + [
        ["name"],
        ["file_type"],
        ["name", "file_type"],
    ]


def test_the_same_naming_with_other_values_is_not_noted() -> None:
    names = [
        "Light_M31_300.0s_0001.fits",
        "Light_NGC 7000_60s_0002.fit",
        "Light_Heart Nebula_5s_3.FITS",
    ]
    assert notes(*names) == [[], [], []]


def test_no_note_without_a_clear_majority() -> None:
    assert notes("test.fits", NINA.format(25)) == [[], []]
    assert notes("a.fits", "b.fits", NINA.format(1), NINA.format(2)) == [[]] * 4


def test_only_files_of_the_same_group_are_compared() -> None:
    lights = [frame(name=NINA.format(day)) for day in (25, 26, 27)]
    flats = [
        frame(kind="flat", name="masterFlat.xisf", master=True),
        frame(kind="flat", name="f.xisf"),
    ]
    broken = Frame(path="b", name="b.txt", kind="light", error="Unsupported")
    result = arrange([*lights, *flats, broken])
    assert not any(p.notes for p in result.placements)


def test_a_type_guessed_from_pixels_is_noted() -> None:
    assert notes("a.tif", kind_source="pixels") == [["guessed"]]


def test_a_file_turned_off_only_changes_the_warnings() -> None:
    frames = [frame(), frame(filter="O", exposure=300), FLAT, DARK]
    on = arrange(frames)
    assert [w.type for w in on.warnings] == ["no_dark", "no_dark", "no_flat"]
    off = arrange([f.model_copy(update={"enabled": i in (0, 3)}) for i, f in enumerate(frames)])
    assert off.placements == on.placements
    assert [(w.type, w.exposure, w.filter) for w in off.warnings] == [
        ("no_dark", 600, None),
        ("no_flat", None, "H"),
    ]


def test_calibrated_file_is_left_out() -> None:
    result = arrange([frame(calibrated=True), DARK])
    assert result.placements[0].problems == ["calibrated"]
    assert result.warnings == []


def test_exact_copies_are_left_out() -> None:
    result = arrange([frame(), frame(path="b"), frame(path="c", kind="flat")], {"b"})
    assert [p.problems for p in result.placements] == [[], ["copy"], []]


def test_patterns_are_not_mixed() -> None:
    usual = frame(pattern="RGGB")
    others = [frame(pattern="BGGR"), frame(), frame(kind="dark"), frame(kind="flat", pattern="GBRG")]
    result = arrange([usual, usual, usual, *others])
    assert [p.problems for p in result.placements[3:]] == [["pattern"], ["pattern"], [], ["pattern"]]
    mono = arrange([frame(), frame(), usual, frame(kind="dark", pattern="RGGB")])
    assert [p.problems for p in mono.placements] == [[], [], ["pattern"], []]
