import json
from functools import cached_property
from hashlib import sha256
from typing import Any, Self

import imagecodecs


class Profiles(list[dict[str, Any]]):
    @cached_property
    def data(self) -> bytes:
        return bytes(imagecodecs.zstd_encode(json.dumps(self).encode(), level=1))

    @cached_property
    def key(self) -> str:
        return sha256(self.data).hexdigest()

    def entry(self) -> dict[str, Any]:
        return {"key": self.key, "length": len(self.data)}

    @classmethod
    def of(cls, stars: list[dict[str, Any]] | None) -> Self | None:
        return stars if stars is None or isinstance(stars, cls) else cls(stars)

    @classmethod
    def read(cls, entry: dict[str, Any], data: bytes) -> Self:
        if sha256(data).hexdigest() != entry["key"]:
            raise ValueError("The file is damaged: the profiles of its stars don't match their checksum")
        found = cls(json.loads(bytes(imagecodecs.zstd_decode(data))))
        found.data = data
        return found
