from datetime import datetime

import pytest

from redshift_lab.integration.names import (
    Facts,
    filter_name,
    read_date,
    read_folder,
    read_kind,
    read_name,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "H_2025-08-25_04-18-18_BIN_2x2_-12.00c_g125_600.00s_0011_a",
            Facts(None, False, "H", 600, -12, 125, 2),
        ),
        (
            "masterDark_BIN-2_4144x2822_EXPOSURE-8.00s_EXPTIME-8.0",
            Facts("dark", True, None, 8, None, None, 2),
        ),
        (
            "masterFlat_BIN-2_4144x2822_FILTER-S_mono_EXPTIME-8.0",
            Facts("flat", True, "S", 8, None, None, 2),
        ),
        (
            "Light_M31_300.0s_Bin1_gain100_20230110-203045_-10.0C_0001",
            Facts("light", False, None, 300, -10, 100, 1),
        ),
        ("Light_Dark Shark Nebula_300s", Facts("light", exposure=300)),
        ("B 33_H_300s", Facts(filter="H", exposure=300)),
        ("G_0001", Facts(filter="G")),
        ("Dark300s", Facts("dark", exposure=300)),
        ("NGC 7000 S_300s", Facts(filter="S", exposure=300)),
        ("NGC 7000 S_1", Facts(filter="S")),
        ("DarkShark_LIGHT_Ha_300s_0001", Facts("light", filter="H", exposure=300)),
        ("LDN 1235 Dark Shark_Light_300s", Facts("light", exposure=300)),
        ("Dark Shark Nebula_300s", Facts(exposure=300)),
        ("Dark_Ha_300s", Facts("dark", filter="H", exposure=300)),
        ("Bias_3.2E-05s_0001", Facts("bias", exposure=3.2e-05)),
        ("Flat_Ha_0,5s_0001", Facts("flat", filter="H", exposure=0.5)),
        ("dark_300_secs", Facts("dark", exposure=300)),
        ("dark_5min", Facts("dark", exposure=300)),
        ("M31_gain100_offset50_0001", Facts(gain=100)),
        ("dark_500ms", Facts("dark", exposure=0.5)),
    ],
)
def test_read_name(name: str, expected: Facts) -> None:
    assert read_name(name) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("master flat", ("flat", True)),
        ("MasterFlat", ("flat", True)),
        ("MASTER_BIAS", ("bias", True)),
        ("masterdarkflat", ("dark_flat", True)),
        ("dark flat", ("dark_flat", False)),
        ("Flat-Dark", ("dark_flat", False)),
        ("FD_001", ("dark_flat", False)),
        ("DARKFLAT", ("dark_flat", False)),
        ("Light Frame", ("light", False)),
        ("flats", ("flat", False)),
        ("Flat1", ("flat", False)),
        ("offset_0001", ("bias", False)),
        ("zero", ("bias", False)),
        ("biases", ("bias", False)),
        ("superbias", ("bias", False)),
        ("SKYFLAT", ("flat", False)),
        ("domeflats", ("flat", False)),
        ("Dark Frame", ("dark", False)),
        ("Dark Library", ("dark", False)),
        ("Flatiron", (None, False)),
        ("Horsehead", (None, False)),
    ],
)
def test_read_kind(text: str, expected: tuple[str | None, bool]) -> None:
    assert read_kind(text) == expected


def test_offset_is_a_setting_beside_an_exposure() -> None:
    assert read_name("M31_offset_30_300s").kind is None


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("NGC7000_Ha_01", "H"),
        ("M31-H-alpha-1", "H"),
        ("x_OIII_1", "O"),
        ("x_O3_1", "O"),
        ("SIIFlat", "S"),
        ("x_Lum_1", "L"),
        ("Red_1", "R"),
        ("Flat_FILTER-UHC_1", "UHC"),
        ("a_R_B_1", None),
        ("Flat_FILTER-NoFilter_CFA", None),
        ("Flat_NoFilter_CFA", None),
        ("Light_M31_L-eXtreme_300s", "L-eXtreme"),
        ("Light_M31_L-Pro_300s", "L-Pro"),
        ("Flat_FILTER-L-eXtreme_CFA", "L-eXtreme"),
        ("FilterHa_1", "H"),
        ("filter_H_1", "H"),
        ("Heart", None),
    ],
)
def test_filter_in_name(name: str, expected: str | None) -> None:
    assert read_name(name).filter == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("H", "H"),
        ("Ha 3nm", "H"),
        ("O-III", "O"),
        ("Luminance", "L"),
        ("Baader R", "R"),
        ("L-eXtreme", "L-eXtreme"),
        ("Optolong L-Extreme", "L-eXtreme"),
        ("UHC", "UHC"),
        ("", None),
        ("None", None),
    ],
)
def test_filter_name(value: str, expected: str | None) -> None:
    assert filter_name(value) == expected


@pytest.mark.parametrize(
    ("name", "kind", "filter_"),
    [
        ("RedShiftLab", None, None),
        ("Red", None, "R"),
        ("H", None, "H"),
        ("Heart Ha 300s", None, "H"),
        ("Flats_OIII", "flat", "O"),
        ("Flats_R", "flat", "R"),
        ("Lights", "light", None),
    ],
)
def test_read_folder(name: str, kind: str | None, filter_: str | None) -> None:
    facts = read_folder(name)
    assert (facts.kind, facts.filter) == (kind, filter_)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "H_2025-08-25_04-18-18_BIN_2x2_-12.00c_g125_600.00s_0011_a",
            datetime(2025, 8, 25, 4, 18, 18),
        ),
        ("Light_M31_20250825T041818_001", datetime(2025, 8, 25, 4, 18, 18)),
        ("Flat_20250825-041818", datetime(2025, 8, 25, 4, 18, 18)),
        ("Flat_2025-08-25_0011", datetime(2025, 8, 25, 20)),
        ("Flat_2025-08-25_-12.00c", datetime(2025, 8, 25, 20)),
        ("Flat_20250825_999999", datetime(2025, 8, 25, 20)),
        ("Light_20250825_0003_30s", datetime(2025, 8, 25, 20)),
        ("Light_20259941_001", None),
        ("masterFlat_BIN-2_4144x2822_FILTER-H", None),
    ],
)
def test_read_date(text: str, expected: datetime | None) -> None:
    assert read_date(text) == expected
