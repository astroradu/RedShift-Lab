from datetime import date, datetime
from itertools import count
from typing import Any

import pytest

from redshift_lab.integration.detect import Frame
from redshift_lab.integration.names import Kind
from redshift_lab.integration.plan import (
    Link,
    MovedLink,
    Node,
    Plan,
    Slot,
    night_of,
    plan,
)

_paths = count()


def frame(kind: Kind = "light", **changes: Any) -> Frame:
    usual = {"path": f"/{next(_paths)}", "name": "a", "kind": kind, "kind_source": "user"}
    settings = {"filter": "H", "exposure": 600, "gain": 125, "temperature": -12, "binning": 2}
    size = {"width": 4144, "height": 2822, "channels": 1, "taken": night(24)}
    return Frame(**{**usual, **settings, **size, **changes})


def night(day: int) -> datetime:
    return datetime(2025, 8, day, 23)


def nodes(result: Plan, kind: Kind) -> list[Node]:
    return [n for n in result.nodes if n.kind == kind]


def link(result: Plan, kind: Kind, slot: Slot) -> Link | None:
    (target,) = nodes(result, kind)
    found = [i for i in result.links if (i.target, i.slot) == (target.id, slot)]
    assert len(found) <= 1
    return found[0] if found else None


def source(result: Plan, kind: Kind, slot: Slot) -> Node | None:
    found = link(result, kind, slot)
    return next(n for n in result.nodes if n.id == found.source) if found else None


@pytest.mark.parametrize(
    ("taken", "day"),
    [
        (datetime(2025, 8, 24, 12), 24),
        (datetime(2025, 8, 25, 11, 59), 24),
        (datetime(2025, 8, 25, 0, 30), 24),
    ],
)
def test_nights(taken: datetime, day: int) -> None:
    assert night_of(taken) == date(2025, 8, day)


@pytest.mark.parametrize("kind", ["light", "flat"])
def test_split_by_day(kind: Kind) -> None:
    frames = [frame(kind, taken=night(24)), frame(kind, taken=night(26))]
    split = nodes(plan(frames, True, []), kind)
    assert sorted((n.night, n.count) for n in split) == [
        (date(2025, 8, 24), 1),
        (date(2025, 8, 26), 1),
    ]
    (joined,) = nodes(plan(frames, False, []), kind)
    assert (joined.night, joined.count, joined.seconds) == (None, 2, 1200)


@pytest.mark.parametrize("by_day", [True, False])
@pytest.mark.parametrize("kind", ["dark", "dark_flat", "bias"])
def test_calibration_never_splits_by_day(kind: Kind, by_day: bool) -> None:
    frames = [frame(kind, taken=night(1)), frame(kind, taken=night(24), filter=None)]
    (node,) = plan(frames, by_day, []).nodes
    assert (node.count, node.night, node.filter) == (2, None, None)


def test_filter_exposure_and_gain_split() -> None:
    frames = [frame(), frame(filter="O"), frame(exposure=300), frame(gain=0)]
    assert len(plan(frames, True, []).nodes) == 4
    (node,) = plan([frame(), frame(exposure=600.1)], True, []).nodes
    assert node.count == 2


def test_temperature_split() -> None:
    def counts(kind: Kind) -> list[int]:
        frames = [frame(kind, temperature=t) for t in (0, -12, -10, -11.5)]
        return sorted(n.count for n in plan(frames, True, []).nodes)

    assert counts("dark") == [1, 3]
    assert counts("flat") == [4]


def test_drifting_exposures_are_not_one_group() -> None:
    flats = [frame("flat", exposure=2 * 1.018**i) for i in range(40)]
    groups = nodes(plan(flats, True, []), "flat")
    assert len(groups) > 10
    assert sum(n.count for n in groups) == 40


def test_bias_ignores_exposure_and_temperature() -> None:
    frames = [frame("bias", exposure=0.001), frame("bias", exposure=None, temperature=5)]
    assert [n.count for n in plan(frames, True, []).nodes] == [2]


def test_only_usable_frames() -> None:
    odd = [frame(enabled=False), frame(width=100), frame(error="bad"), frame("unknown")]
    (node,) = plan([frame(), frame(), frame(), *odd], True, []).nodes
    assert node.count == 3


def test_masters_stand_alone() -> None:
    masters = [frame("dark", master=True, path=f"/{p}/m.xisf", name="m.xisf") for p in "ab"]
    result = plan([*masters, frame("dark")], True, [])
    assert sorted((n.master, n.name or "", n.count) for n in result.nodes) == [
        (False, "", 1),
        (True, "m.xisf", 1),
        (True, "m.xisf", 1),
    ]
    assert len({n.id for n in result.nodes}) == 3


def test_undated() -> None:
    result = plan([frame(), frame(taken=None)], True, [])
    assert [n.night for n in result.nodes].count(None) == 1
    assert len(result.nodes) == 2


def test_dark_by_exposure_gain_temperature() -> None:
    def dark(*darks: Frame) -> Node | None:
        return source(plan([frame(), *darks], True, []), "light", "dark")

    near = frame("dark")
    assert dark(frame("dark", exposure=300)) is None
    chosen = dark(near, frame("dark", gain=0), frame("dark", gain=0))
    assert chosen and chosen.gain == 125
    chosen = dark(frame("dark", gain=None), frame("dark", gain=0), frame("dark", gain=0))
    assert chosen and chosen.gain is None
    chosen = dark(near, frame("dark", temperature=0), frame("dark", temperature=0))
    assert chosen and chosen.temperature == -12


def test_bias_stands_in() -> None:
    flat, bias = frame("flat", exposure=8), frame("bias", exposure=0)
    with_bias = plan([frame(), flat, bias], True, [])
    for kind, slot in (("light", "dark"), ("flat", "dark_flat")):
        chosen = source(with_bias, kind, slot)
        assert chosen and chosen.kind == "bias"
    without = plan([frame(), flat], True, [])
    assert link(without, "light", "dark") is None
    assert link(without, "flat", "dark_flat") is None


def test_dark_flat_before_bias() -> None:
    frames = [frame("flat", exposure=8), frame("bias"), frame("dark_flat", exposure=8)]
    chosen = source(plan(frames, True, []), "flat", "dark_flat")
    assert chosen and chosen.kind == "dark_flat"


def flats_of(frames: list[Frame]) -> dict[datetime, datetime | None]:
    when = {f.path: f.taken for f in frames}
    result = plan(frames, True, [])
    by_id = {n.id: n for n in result.nodes}
    flats = {i.target: by_id[i.source] for i in result.links if i.slot == "flat"}
    found: dict[datetime, datetime | None] = {}
    for light in nodes(result, "light"):
        for path in light.paths:
            taken = when[path]
            assert taken
            source = flats.get(light.id)
            found[taken] = min(t for p in source.paths if (t := when[p])) if source else None
    return found


def test_flats_go_to_the_lights_before_them() -> None:
    first, second = datetime(2025, 8, 26, 9), datetime(2025, 8, 29, 18)
    lights = [frame(taken=night(day)) for day in (20, 24, 25, 26, 28)]
    flats = [frame("flat", taken=first), frame("flat", taken=second)]
    found = flats_of([*flats[::-1], *lights])
    assert found == {
        night(20): first,
        night(24): first,
        night(25): first,
        night(26): second,
        night(28): second,
    }
    assert not any(i.differs for i in plan([*flats, *lights], True, []).links)


@pytest.mark.parametrize("hour", [9, 13, 15, 18])
def test_the_hour_of_the_flats_does_not_matter(hour: int) -> None:
    flats = datetime(2025, 8, 25, hour)
    other = datetime(2025, 8, 26, 9)
    frames = [frame(), frame(taken=night(25))]
    frames += [frame("flat", taken=flats), frame("flat", taken=other)]
    assert flats_of(frames) == {night(24): flats, night(25): other}


def test_flats_in_the_middle_of_a_night() -> None:
    middle, morning = datetime(2025, 8, 25, 1), datetime(2025, 8, 25, 7)
    early, late = night(24), datetime(2025, 8, 25, 3)
    frames = [frame(taken=early), frame(taken=late)]
    frames += [frame("flat", taken=middle), frame("flat", taken=morning)]
    assert flats_of(frames) == {early: middle, late: morning}


def test_flats_of_one_set_stay_together() -> None:
    evening = [datetime(2025, 8, 25, 23, 50), datetime(2025, 8, 26, 0, 10)]
    (flats,) = nodes(plan([frame("flat", taken=t) for t in evening], True, []), "flat")
    assert (flats.count, flats.night) == (2, date(2025, 8, 25))
    later = frame("flat", taken=datetime(2025, 8, 26, 9))
    found = flats_of([frame(), later, *(frame("flat", taken=t) for t in evening)])
    assert found == {night(24): evening[0]}


def test_only_lights_of_the_same_filter_count() -> None:
    flats = [
        frame("flat", taken=datetime(2025, 8, 25, h), filter=f) for h, f in ((9, "O"), (10, "H"))
    ]
    result = plan([frame(), *flats], True, [])
    chosen = source(result, "light", "flat")
    assert chosen and chosen.filter == "H"


def test_lights_after_the_last_flats() -> None:
    flats = [frame("flat", taken=datetime(2025, 8, day, 9)) for day in (20, 22)]
    result = plan([frame(), *flats], True, [])
    found, node = link(result, "light", "flat"), source(result, "light", "flat")
    assert node and node.night == date(2025, 8, 22)
    assert found and (found.differs, found.manual) == (["night"], False)


def test_moved_to_other_flats() -> None:
    flats = [frame("flat", taken=datetime(2025, 8, day, 9)) for day in (25, 28)]
    frames = [frame(), *flats]
    before = plan(frames, True, [])
    (light,) = nodes(before, "light")
    later = max(nodes(before, "flat"), key=lambda n: n.night or date.min)
    moved = MovedLink(target=light.id, slot="flat", source=later.id)
    found = link(plan(frames, True, [moved]), "light", "flat")
    assert found and found.differs == ["night"]


def test_freed_by_the_user() -> None:
    frames = [frame(), frame("dark"), frame("dark", exposure=30.0)]
    before = plan(frames, True, [])
    light, dark = nodes(before, "light")[0].id, source(before, "light", "dark")
    assert dark
    assert before.freed == []
    other = next(n.id for n in nodes(before, "dark") if n.id != dark.id)
    for instead in (None, other):
        moved = MovedLink(target=light, slot="dark", source=instead)
        assert plan(frames, True, [moved]).freed == [dark.id]


def test_master_dark_flat_wins_whatever_its_temperature() -> None:
    frames = [frame("flat"), frame("dark_flat"), frame("dark_flat", master=True, temperature=None)]
    chosen = source(plan(frames, True, []), "flat", "dark_flat")
    assert chosen and chosen.master


def test_nodes_list_their_files() -> None:
    frames = [frame(), frame(), frame(enabled=False)]
    (node,) = plan(frames, True, []).nodes
    assert sorted(node.paths) == sorted(f.path for f in frames[:2])


def test_no_flat_from_another_filter() -> None:
    assert link(plan([frame(), frame("flat", filter="O")], True, []), "light", "flat") is None


def test_split_off_picks_nearest_master_flat() -> None:
    flats = [frame("flat", master=True, taken=night(day)) for day in (1, 23)]
    result = plan([frame(), *flats], False, [])
    found, node = link(result, "light", "flat"), source(result, "light", "flat")
    assert node and node.night == date(2025, 8, 23)
    assert found and found.differs == []


def test_master_wins_a_tie() -> None:
    darks = [frame("dark") for _ in range(20)]
    chosen = source(plan([frame(), *darks, frame("dark", master=True)], True, []), "light", "dark")
    assert chosen and chosen.master


def test_master_flat_has_no_input() -> None:
    result = plan([frame("flat", master=True), frame("bias")], True, [])
    assert [n.slots for n in result.nodes] == [[], []]
    assert result.links == []


def test_differs_needs_both_values() -> None:
    result = plan([frame(), frame("dark", gain=None, temperature=None)], True, [])
    found = link(result, "light", "dark")
    assert found and found.differs == []
    found = link(plan([frame(), frame("dark", gain=0, temperature=0)], True, []), "light", "dark")
    assert found and found.differs == ["gain", "temperature"]


def test_moved_link() -> None:
    frames = [frame(), frame("flat"), frame("flat", filter="O")]
    before = plan(frames, True, [])
    (light,) = nodes(before, "light")
    other = next(n for n in nodes(before, "flat") if n.filter == "O")
    moved = MovedLink(target=light.id, slot="flat", source=other.id)
    found = link(plan(frames, True, [moved]), "light", "flat")
    assert found == Link(**moved.model_dump(), manual=True, differs=["filter"])


def test_moved_link_falls_back() -> None:
    frames = [frame(), frame("flat"), frame("dark")]
    before = plan(frames, True, [])
    (light,), (dark,) = nodes(before, "light"), nodes(before, "dark")
    for gone in ("missing", dark.id):
        moved = MovedLink(target=light.id, slot="flat", source=gone)
        assert plan(frames, True, [moved]) == before
    assert plan(frames, True, [MovedLink(target="missing", slot="flat", source=dark.id)]) == before


def test_emptied_inputs_stay_empty() -> None:
    flats = [frame("flat", exposure=8), frame("dark_flat", exposure=8)]
    frames = [frame(), frame(filter="O"), frame("dark"), *flats, frame("bias")]
    before = plan(frames, True, [])
    light = next(n for n in nodes(before, "light") if n.filter == "H")
    (flat,) = nodes(before, "flat")

    def emptied(target: Node, slot: Slot) -> tuple[Plan, str | None]:
        after = plan(frames, True, [MovedLink(target=target.id, slot=slot, source=None)])
        gone = [i for i in before.links if i not in after.links]
        assert [(i.target, i.slot) for i in gone] == [(target.id, slot)]
        assert len(after.links) == len(before.links) - 1
        return after, next(n.outcome for n in after.nodes if n.id == light.id)

    assert light.outcome == "full"
    assert emptied(light, "flat")[1] == "dark_only"
    assert emptied(light, "dark")[1] == "as_is"
    after, result = emptied(flat, "dark_flat")
    assert (nodes(after, "flat")[0].unused, result) == (True, "dark_only")


def test_ids_are_stable() -> None:
    frames = [frame(), frame(filter="O"), frame("dark"), frame("flat"), frame("bias")]
    before = plan(frames, True, [])
    assert plan(frames[::-1], True, []) == before
    after = plan([*frames, frame()], True, [])
    assert [n.id for n in after.nodes] == [n.id for n in before.nodes]


def outcome(*others: Frame) -> str | None:
    (light,) = nodes(plan([frame(), *others], True, []), "light")
    return light.outcome


def test_outcomes() -> None:
    dark, bias = frame("dark"), frame("bias")
    flat, dark_flat = frame("flat", exposure=8), frame("dark_flat", exposure=8)
    assert outcome(dark, flat, dark_flat) == "full"
    assert outcome(bias, flat) == "bias_flat"
    assert outcome(dark) == "dark_only"
    assert outcome(bias) == "bias_only"
    assert outcome(frame("flat", master=True)) == "as_is"
    assert outcome(flat) == "as_is"
    assert outcome() == "as_is"
    assert outcome(dark, flat) == "dark_only"


def test_unused_flats_are_marked() -> None:
    def unused(*frames: Frame) -> list[bool]:
        return [n.unused for n in nodes(plan(list(frames), True, []), "flat")]

    assert unused(frame("flat")) == [True]
    assert unused(frame("flat"), frame("bias")) == [False]
    assert unused(frame("flat", master=True)) == [False]


def test_moved_link_changes_the_outcome() -> None:
    frames = [frame(), frame("dark"), frame("bias"), frame("flat", exposure=8)]
    before = plan(frames, True, [])
    (light,), (bias,) = nodes(before, "light"), nodes(before, "bias")
    moved = MovedLink(target=light.id, slot="dark", source=bias.id)
    (light,) = nodes(plan(frames, True, [moved]), "light")
    assert light.outcome == "bias_flat"


def test_totals() -> None:
    lights = [frame() for _ in range(3)] + [frame(filter="O", exposure=60) for _ in range(2)]
    result = plan([*lights, frame("dark"), frame("flat", master=True)], True, [])
    assert (result.calibrated, result.uncalibrated) == (3, 2)
    light = 4144 * 2822 * 4
    assert 2 * light < result.compact_bytes < result.bytes < (5 + 2) * light


def test_master_light_is_left_alone() -> None:
    result = plan([frame(master=True), frame("dark")], True, [])
    (light,) = nodes(result, "light")
    assert (light.outcome, light.slots) == (None, [])
    assert (result.calibrated, result.uncalibrated) == (0, 0)


def test_flats_with_their_own_black_level() -> None:
    lights = [frame(), frame("dark")]
    alone = plan([*lights, frame("flat", exposure=2, black=True)], False, [])
    (flat,), (light,) = nodes(alone, "flat"), nodes(alone, "light")
    assert (flat.own_black, flat.unused, light.outcome) == (True, False, "full")
    some = [frame("flat", exposure=2, black=True), frame("flat", exposure=2)]
    (flat,) = nodes(plan([*lights, *some], False, []), "flat")
    assert (flat.own_black, flat.unused) == (False, True)
    with_bias = plan([*lights, frame("flat", exposure=2, black=True), frame("bias")], False, [])
    (flat,) = nodes(with_bias, "flat")
    assert (flat.own_black, flat.unused) == (False, False)


def test_copies_stay_out() -> None:
    frames = [frame(), frame("dark"), frame("dark")]
    (dark,) = nodes(plan(frames, False, [], {frames[2].path}), "dark")
    assert dark.paths == [frames[1].path]
