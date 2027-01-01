import re
from collections.abc import Callable
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

type Value = NDArray[np.float32] | np.float32

CHANNELS = "rgb"
LONGEST = 500
_DEEPEST = 60


class Scope(Protocol):
    def value(
        self, name: str, channel: int | None
    ) -> Value: ...
    def measured(
        self, what: str, name: str, channel: int | None
    ) -> np.float32: ...


type Node = Callable[[Scope], Value]


class ExpressionError(ValueError):
    def __init__(self, text: str, start: int, end: int) -> None:
        super().__init__(text)
        self.start, self.end = start, end


class Expression(NamedTuple):
    work: Node
    used: frozenset[str]
    whole: frozenset[str]


class Token(NamedTuple):
    kind: str
    text: str
    start: int
    end: int


_TOKENS = re.compile(
    r"\s*(?:(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_]\w*)"
    r"|(?P<sign>&&|\|\||[<>=!]=|[-+*/^()<>!,.~]))",
    re.ASCII,
)

_ONE = np.float32(1)


def _number(condition: object) -> Value:
    out: Value = np.asarray(condition, np.float32)[()]
    return out


def _opposite(x: Value) -> Value:
    return _number(x == 0)


def _midtones(x: Value, m: Value) -> Value:
    x = np.clip(x, 0, 1)
    return np.divide((m - _ONE) * x, (2 * m - _ONE) * x - m)


def _least(*values: Value) -> Value:
    out = values[0]
    for v in values[1:]:
        out = np.minimum(out, v)
    return out


def _most(*values: Value) -> Value:
    out = values[0]
    for v in values[1:]:
        out = np.maximum(out, v)
    return out


def _mean(*values: Value) -> Value:
    out = values[0]
    for v in values[1:]:
        out = np.add(out, v)
    return np.divide(out, np.float32(len(values)))


FUNCTIONS: dict[str, tuple[int | None, Callable[..., Value]]] = {
    "min": (None, _least),
    "max": (None, _most),
    "mean": (None, _mean),
    "clip": (3, lambda x, low, high: np.minimum(np.maximum(x, low), high)),
    "if": (3, lambda test, yes, no: np.where(test != 0, yes, no)[()]),
    "midtones": (2, _midtones),
    "mtf": (2, _midtones),
    "abs": (1, np.abs),
    "sqrt": (1, np.sqrt),
    "exp": (1, np.exp),
    "ln": (1, np.log),
    "log": (1, np.log10),
    "sin": (1, np.sin),
    "cos": (1, np.cos),
}
MEASURES = ("median", "average", "deviation", "lowest", "highest")
CONSTANTS = {"pi": np.float32(np.pi)}
RESERVED = frozenset((*FUNCTIONS, *MEASURES, *CONSTANTS))

_COMPARE: dict[str, Callable[[Value, Value], object]] = {
    "<": np.less,
    ">": np.greater,
    "<=": np.less_equal,
    ">=": np.greater_equal,
    "==": np.equal,
    "!=": np.not_equal,
}
_MATHS: dict[str, Callable[[Value, Value], Value]] = {
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": np.divide,
    "^": np.power,
}


def parse(text: str, images: frozenset[str], numbers: frozenset[str]) -> Expression:
    return _Parser(text, images, numbers).run()


def _tokens(text: str) -> list[Token]:
    out, at, end = [], 0, len(text.rstrip())
    while at < end:
        found = _TOKENS.match(text, at)
        if not found or not found.lastgroup:
            at += len(text[at:]) - len(text[at:].lstrip())
            raise ExpressionError(f"“{text[at]}” can't be used here", at, at + 1)
        kind = found.lastgroup
        out.append(Token(kind, found[kind], found.start(kind), found.end(kind)))
        at = found.end()
        if len(out) > LONGEST:
            raise ExpressionError("This formula is too long", out[-1].start, end)
    return [*out, Token("end", "", end, end)]


class _Parser:
    def __init__(self, text: str, images: frozenset[str], numbers: frozenset[str]) -> None:
        self._tokens, self._images, self._numbers = _tokens(text), images, numbers
        self._at = self._depth = 0
        self._used: set[str] = set()
        self._whole: set[str] = set()

    def run(self) -> Expression:
        work = self._either()
        if self._now.kind != "end":
            if self._now.text == ")":
                raise self._error("This bracket was never opened")
            raise self._unexpected()
        return Expression(work, frozenset(self._used), frozenset(self._whole))

    @property
    def _now(self) -> Token:
        return self._tokens[self._at]

    def _error(self, text: str, token: Token | None = None) -> ExpressionError:
        token = token or self._now
        return ExpressionError(text, token.start, token.end)

    def _unexpected(self) -> ExpressionError:
        if self._now.kind == "sign":
            return self._error(f"“{self._now.text}” can't be used here")
        return self._error(f"There is no operator before “{self._now.text}”")

    def _take(self, *signs: str) -> str | None:
        token = self._now
        if token.kind != "sign" or token.text not in signs:
            return None
        self._at += 1
        return token.text

    def _either(self) -> Node:
        left = self._both()
        while self._take("||"):
            left = _joined(left, self._both(), lambda a, b: _number((a != 0) | (b != 0)))
        return left

    def _both(self) -> Node:
        left = self._compared()
        while self._take("&&"):
            left = _joined(left, self._compared(), lambda a, b: _number((a != 0) & (b != 0)))
        return left

    def _compared(self) -> Node:
        left = self._sum()
        if sign := self._take(*_COMPARE):
            compare = _COMPARE[sign]
            left = _joined(left, self._sum(), lambda a, b: _number(compare(a, b)))
            if self._now.text in _COMPARE:
                raise self._error("Join comparisons with &&, as in a > 0.1 && a < 0.5")
        return left

    def _sum(self) -> Node:
        left = self._product()
        while sign := self._take("+", "-"):
            left = _joined(left, self._product(), _MATHS[sign])
        return left

    def _product(self) -> Node:
        left = self._signed()
        while sign := self._take("*", "/"):
            left = _joined(left, self._signed(), _MATHS[sign])
        return left

    def _signed(self) -> Node:
        signs = []
        while sign := self._take("-", "+", "!"):
            signs.append(sign)
        if len(signs) > _DEEPEST:
            raise self._error("Too many signs in a row")
        out = self._power()
        for sign in reversed(signs):
            if sign != "+":
                out = _applied(out, np.negative if sign == "-" else _opposite)
        return out

    def _power(self) -> Node:
        base = self._value()
        if self._take("^"):
            self._deeper()
            base = _joined(base, self._signed(), _MATHS["^"])
            self._depth -= 1
        return base

    def _deeper(self) -> None:
        self._depth += 1
        if self._depth > _DEEPEST:
            raise self._error("Too many brackets in each other")

    def _value(self) -> Node:
        token = self._now
        if self._take("("):
            self._deeper()
            inside = self._either()
            self._close(token)
            self._depth -= 1
            return inside
        if self._take("~"):
            self._deeper()
            inverted = _applied(self._value(), lambda x: np.subtract(_ONE, x))
            self._depth -= 1
            return inverted
        if token.kind == "number":
            self._at += 1
            constant = np.float32(token.text)
            return lambda scope: constant
        if token.kind != "name":
            before = f"There is a value missing before “{token.text}”"
            raise self._error(before if token.text else "The formula isn't finished")
        self._at += 1
        name = token.text
        if name in FUNCTIONS:
            return self._called(token)
        if name in MEASURES:
            return self._measured(token)
        if name in CONSTANTS:
            return lambda scope: CONSTANTS[name]
        if name in self._numbers:
            return lambda scope: scope.value(name, None)
        channel = self._image(token)
        return lambda scope: scope.value(name, channel)

    def _image(self, token: Token) -> int | None:
        if token.text not in self._images:
            raise self._error(f"Nothing is named “{token.text}”", token)
        self._used.add(token.text)
        if not self._take("."):
            self._whole.add(token.text)
            return None
        if self._now.text not in CHANNELS or not self._now.text:
            raise self._error("Only .r, .g or .b can follow the name of an image")
        self._at += 1
        return CHANNELS.index(self._tokens[self._at - 1].text)

    def _open(self, name: Token) -> Token:
        bracket = self._now
        if not self._take("("):
            raise self._error(f"“{name.text}” needs brackets: {name.text}(…)", name)
        self._deeper()
        return bracket

    def _close(self, opened: Token) -> None:
        if not self._take(")"):
            if self._now.kind == "end":
                raise self._error("This bracket is never closed", opened)
            raise self._unexpected()

    def _called(self, name: Token) -> Node:
        opened = self._open(name)
        values = [self._either()]
        while self._take(","):
            values.append(self._either())
        self._close(opened)
        self._depth -= 1
        count, work = FUNCTIONS[name.text]
        if len(values) != count and (count is not None or len(values) < 2):
            needs = (
                "at least 2 values"
                if count is None
                else "1 value"
                if count == 1
                else f"{count} values"
            )
            raise self._error(f"“{name.text}” needs {needs}, not {len(values)}", name)
        return lambda scope: work(*(v(scope) for v in values))

    def _measured(self, name: Token) -> Node:
        opened = self._open(name)
        image = self._now
        if image.kind != "name" or image.text in self._numbers or image.text in RESERVED:
            raise self._error(
                f"“{name.text}” is measured on an image, so it needs the name of one", name
            )
        self._at += 1
        channel = self._image(image)
        self._close(opened)
        self._depth -= 1
        return lambda scope: scope.measured(name.text, image.text, channel)


def _joined(a: Node, b: Node, work: Callable[[Value, Value], Value]) -> Node:
    return lambda scope: work(a(scope), b(scope))


def _applied(a: Node, work: Callable[[Value], Value]) -> Node:
    return lambda scope: work(a(scope))
