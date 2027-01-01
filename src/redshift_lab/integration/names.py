import re
from datetime import datetime
from typing import Literal, NamedTuple

type Kind = Literal["light", "dark", "flat", "dark_flat", "bias", "unknown"]


class Facts(NamedTuple):
    kind: Kind | None = None
    master: bool = False
    filter: str | None = None
    exposure: float | None = None
    temperature: float | None = None
    gain: float | None = None
    binning: int | None = None


_START = r"(?<![a-z0-9.])"
_END = r"(?![a-z0-9])"
_NUMBER = r"(\d+(?:[.,]\d+)?(?:e[-+]?\d+)?)"
_LABELLED_EXPOSURE = re.compile(rf"{_START}exp(?:osure|time)?[-_ =]?{_NUMBER}s?{_END}")
_EXPOSURE = re.compile(rf"(?<![0-9.,]){_NUMBER}(?:[\s_]?(ms|secs?|seconds|mins?|minutes)|s){_END}")
_TEMPERATURE = re.compile(rf"(?<![a-z0-9.])((?:(?<![0-9])-)?\d+(?:\.\d+)?)°?c{_END}")
_GAIN = re.compile(rf"{_START}(?:gain[-_ =]?|g){_NUMBER}{_END}")
_BINNING = re.compile(
    rf"{_START}bin(?:ning)?[-_ =]?([1-9])(?:x[1-9])?{_END}|{_START}([1-9])x\2{_END}"
)
_SIZE = re.compile(rf"{_START}\d{{3,5}}x\d{{3,5}}{_END}")
_CATALOGUE = re.compile(rf"{_START}[bcms] \d{{1,3}}{_END}")

_WORD_START = r"(?:^|(?<= ))(master ?)?"
_WORD_END = r"s?(?= |\d|$)"
_DARK_FLAT = re.compile(rf"{_WORD_START}(?:dark ?flat|flat ?dark|df|fd){_WORD_END}")
_AFTER_DARK = (
    "frames?|masters?|library|calibration|current|gain|offset|temp|bin|iso|mono|raw|filter|"
    "halpha|oiii|sii|lum|luminance|red|green|blue|light|flat|bias"
)
_KIND = re.compile(
    rf"{_WORD_START}(?:(?:sky|dome|twilight|dawn|dusk|super) ?)?"
    rf"(light|dark(?! (?!(?:{_AFTER_DARK})\b)[a-z]{{3,}}\b)|flat|bias(?:es)?){_WORD_END}"
)
_OFFSET = re.compile(rf"{_WORD_START}(?:offset|zero){_WORD_END}")
_MASTER = re.compile(r"(?:^| )masters?(?= |$)")

_NAMED_FILTER = re.compile(
    r"(?<![A-Za-z])(?:(?i:filter)[-_ =]|[Ff]ilter(?=[A-Z]))"
    r"((?:(?!-(?i:bin|exp|gain|mono|\d))[^_\s])+)"
)
_L_SERIES = re.compile(r"(?:^| )l ?(e ?xtreme|e ?nhance|ultimate|pro)(?= |$)")
_L_NAMES = {
    "extreme": "L-eXtreme",
    "enhance": "L-eNhance",
    "ultimate": "L-Ultimate",
    "pro": "L-Pro",
}
_FILTERS: dict[str, str] = {
    **dict.fromkeys(("ha", "h alpha", "halpha", "h a"), "H"),
    **dict.fromkeys(("oiii", "o iii", "o3"), "O"),
    **dict.fromkeys(("sii", "s ii", "s2"), "S"),
    **dict.fromkeys(("lum", "luminance"), "L"),
}
_COLOURS = {"red": "R", "green": "G", "blue": "B"} | {c.lower(): c for c in "HOSLRGB"}
_DATE = re.compile(
    r"(?<!\d)(20\d\d)([-_.]?)(\d\d)\2(\d\d)"
    r"(?:[T_\- ]+(\d\d)([-_.:]?)(\d\d)\6(\d\d))?(?!\d)"
)
_EVENING = 20

_BANDWIDTH = re.compile(r"\d+(?:\.\d+)? ?nm\b")


def read_name(stem: str) -> Facts:
    text = _split_words(stem).lower()

    def take(pattern: re.Pattern[str]) -> re.Match[str] | None:
        nonlocal text
        found = pattern.search(text)
        text = pattern.sub(" ", text)
        return found

    labelled, plain = take(_LABELLED_EXPOSURE), take(_EXPOSURE)
    exposure = None
    if plain:
        unit = plain[2] or "s"
        scale = 0.001 if unit == "ms" else 60 if unit.startswith("m") else 1
        exposure = _number(plain[1]) * scale
    elif labelled:
        exposure = _number(labelled[1])
    temperature, gain, binning = take(_TEMPERATURE), take(_GAIN), take(_BINNING)
    take(_SIZE)
    take(_CATALOGUE)

    kind, master = _find_kind(_spaced(text), offset_is_bias=exposure is None and gain is None)
    named = _NAMED_FILTER.search(stem)
    return Facts(
        kind,
        master,
        filter_name(named[1]) if named else _find_filter(_spaced(text)),
        exposure,
        float(temperature[1]) if temperature else None,
        _number(gain[1]) if gain else None,
        int(binning[1] or binning[2]) if binning else None,
    )


def read_folder(name: str) -> Facts:
    facts = read_name(name)
    text = _spaced(_split_words(name).lower())
    rest = _KIND.sub("", text).strip()
    if facts.filter in _COLOURS.values() and not _named(text, _FILTERS) and rest not in _COLOURS:
        facts = facts._replace(filter=None)
    return facts


def read_date(text: str) -> datetime | None:
    for found in _DATE.finditer(text):
        day = (int(found[1]), int(found[3]), int(found[4]))
        times = [(_EVENING, 0, 0)]
        if found[5]:
            times.insert(0, (int(found[5]), int(found[7]), int(found[8])))
        for time in times:
            try:
                return datetime(*day, *time)
            except ValueError:
                pass
    return None


def read_kind(text: str) -> tuple[Kind | None, bool]:
    return _find_kind(_spaced(_split_words(text).lower()), offset_is_bias=True)


def filter_name(value: str) -> str | None:
    value = value.strip()
    text = _spaced(_BANDWIDTH.sub(" ", value.lower()))
    if not value or text in ("none", "no filter", "nofilter"):
        return None
    if series := _find_l_series(text):
        return series
    if found := _named(text, _FILTERS):
        return found.pop() if len(found) == 1 else value
    return _COLOURS.get(text.rpartition(" ")[2], value)


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def _split_words(text: str) -> str:
    text = re.sub(r"([a-z])([A-Z])|([0-9])([A-Z][a-z])", r"\1\3 \2\4", text)
    return re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)


def _spaced(text: str) -> str:
    return " ".join(re.split(r"[\W_]+", text)).strip()


def _find_kind(text: str, offset_is_bias: bool) -> tuple[Kind | None, bool]:
    kind: Kind | None = None
    if found := _DARK_FLAT.search(text):
        kind = "dark_flat"
    elif found := _KIND.search(text):
        kinds: dict[str, Kind] = {"light": "light", "dark": "dark", "flat": "flat"}
        kind = kinds.get(found[2], "bias")
    elif offset_is_bias and (found := _OFFSET.search(text)):
        kind = "bias"
    return kind, bool((found and found[1]) or _MASTER.search(text))


def _named(text: str, names: dict[str, str]) -> set[str]:
    return {letter for name, letter in names.items() if f" {name} " in f" {text} "}


def _find_l_series(text: str) -> str | None:
    found = _L_SERIES.search(text)
    return _L_NAMES[found[1].replace(" ", "")] if found else None


def _find_filter(text: str) -> str | None:
    if series := _find_l_series(text):
        return series
    for names in (_FILTERS, _COLOURS):
        if found := _named(text, names):
            return found.pop() if len(found) == 1 else None
    return None
