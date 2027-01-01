from itertools import count
from pathlib import Path
from typing import Any, NamedTuple

from redshift_lab.imaging.image import Image
from redshift_lab.imaging.lineage import Made
from redshift_lab.imaging.readers import Raw, read_image
from redshift_lab.imaging.redshift import SUFFIX, Project, read_redshift


class OpenImage(NamedTuple):
    id: str
    name: str
    image: Image
    project: Project
    source: Path | None = None

    @property
    def corner(self) -> tuple[int, int]:
        return 0, 0


def read_file(path: Path) -> tuple[Project, Image]:
    project = read_redshift(path) if path.suffix.lower() == SUFFIX else Project(read_image(path))
    if project.instructions:
        raise ValueError(f"{path.name} has edits that only RedShift Lab can apply. Export it as FITS or XISF first")
    return project, Image(project.raw)


class ImageStore:
    def __init__(self) -> None:
        self._ids = count(1)
        self._images: dict[str, OpenImage] = {}

    def open(self, path: Path) -> OpenImage:
        project, image = read_file(path)
        return self._keep(path.stem, image, project, path)

    def add(self, name: str, raw: Raw, show_dark: bool = False, made: Made | None = None) -> OpenImage:
        project = Project(raw)
        if made:
            project = project._replace(origin=made.origin, family=made.family)
        return self._keep(name, Image(raw, show_dark), project)

    def entry(self, image_id: str) -> OpenImage:
        return self._images[image_id]

    def set_solution(self, image_id: str, solution: dict[str, Any] | None) -> None:
        entry = self._images[image_id]
        self._images[image_id] = entry._replace(project=entry.project._replace(solution=solution))

    def _keep(self, name: str, image: Image, project: Project, source: Path | None = None) -> OpenImage:
        entry = OpenImage(str(next(self._ids)), name, image, project, source)
        self._images[entry.id] = entry
        return entry


store = ImageStore()


def rewound(entry: OpenImage, count: int) -> OpenImage:
    return entry
