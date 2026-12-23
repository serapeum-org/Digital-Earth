"""Models from other 3-D programs, read through the optional `assimp-py`: FBX, COLLADA and 3MF.

VTK has no reader for these. The reader hands over plain arrays; this module turns them into actors, sized in metres and
in the model's own colours.
"""

import logging
import os
import re
import shutil
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

import numpy as np

from digitalearth.base.guards import above_zero

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

__all__ = ["MODEL_FILES", "read_model", "require_reader"]

logger = logging.getLogger(__name__)

#: The file endings read here.
MODEL_FILES = frozenset({".fbx", ".dae", ".3mf"})

#: How many metres each unit is that a 3MF file can name.
_METRES = {
    "micron": 1e-6,
    "millimeter": 1e-3,
    "centimeter": 1e-2,
    "inch": 0.0254,
    "foot": 0.3048,
    "meter": 1.0,
}

#: The loose lines of a COLLADA mesh.
_LINES = re.compile(rb"<(lines|linestrips)\b(?:[^>]*/>|.*?</\1\s*>)", re.DOTALL)

#: Vertex colours, in the surface's arrays.
_PAINT = "paint"


def require_reader() -> Any:
    """Return the package that reads the files.

    Raises:
        ImportError: saying what to install.
    """
    try:
        import assimp_py
    except ImportError as error:
        raise ImportError(
            f"reading {', '.join(sorted(MODEL_FILES))} models needs the models extra: pip install digitalearth[models]"
        ) from error
    return assimp_py


def read_model(path: str) -> list["pv.Actor"]:
    """Read a model as one actor for each of its surfaces, placed and coloured as the file says.

    A model keeps the direction its file calls up, which is y for most of these programs. Animations are left out, and so
    are pictures packed inside the file, which the reader does not hand over.

    Args:
        path: The model's file.

    Returns:
        The actors, in metres. Empty when the model has no surface.

    Raises:
        FileNotFoundError: when there is no such file.
        ImportError: when the `models` extra is not installed.
        ValueError: when the file cannot be read.
    """
    reader = require_reader()
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    steps = (
        reader.Process_Triangulate
        | reader.Process_JoinIdenticalVertices
        # Lines and points come apart from the surfaces, so that each mesh holds one kind.
        | reader.Process_SortByPType
        # FBX is in centimetres; this makes it metres.
        | reader.Process_GlobalScale
    )
    try:
        with _openable(path) as file:
            model = reader.import_file(file, steps)
    except (RuntimeError, ValueError) as error:
        # What the reader says can be about a file before this one, so it is not repeated here.
        raise ValueError(
            f"the file at {path!r} is no {Path(path).suffix.lower()} model the reader understands, or it is empty"
        ) from error
    looks = _Look.all_of(model.materials, Path(path).parent)
    return [
        looks[mesh.material_index].actor(_surface(mesh, place))
        for mesh, place in _placed(model, _unit(path))
        if mesh.num_faces and mesh.num_indices == 3 * mesh.num_faces
    ]


@contextmanager
def _openable(path: str) -> Iterator[str]:
    """Give the reader a file it can open: the model's own, or a copy when something in it or its name is in the way.

    On Windows the reader opens only names in plain ASCII. It also refuses a whole model for one loose line, which
    programs such as SketchUp write into COLLADA for the edges, so these are taken out.

    Args:
        path: The file.

    Yields:
        The path to read.
    """
    text = Path(path).read_bytes() if Path(path).suffix.lower() == ".dae" else b""
    surfaces = _LINES.sub(b"", text)
    if path.isascii() and surfaces == text:
        yield path
        return
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder, "model" + Path(path).suffix.lower())
        if surfaces == text:
            shutil.copyfile(path, copy)
        else:
            copy.write_bytes(surfaces)
        yield str(copy)


def _unit(path: str) -> float:
    """Return how many metres a model's unit is, once the reader has done what it does about units.

    It does so for FBX and COLLADA, and not for 3MF.

    Args:
        path: The model's file.
    """
    if Path(path).suffix.lower() != ".3mf":
        return 1.0
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".model"))
        with archive.open(name) as part:
            head = part.read(4096).decode("utf-8", "replace")
    said = re.search(r"<model\b[^>]*?\sunit\s*=\s*[\"'](\w+)", head)
    return _METRES.get(said[1] if said else "millimeter", 1e-3)


def _placed(model: Any, unit: float) -> Iterator[tuple[Any, np.ndarray]]:
    """Yield every mesh of a model with the 4 by 4 matrix that places it, once for each time it is used.

    Args:
        model: What the reader returned.
        unit: How many metres the model's unit is.
    """
    waiting = [(model.root_node, np.diag([unit, unit, unit, 1.0]))]
    while waiting:
        node, above = waiting.pop()
        place = above @ np.array(node.transformation, dtype="float64")
        for index in node.mesh_indices:
            yield model.meshes[index], place
        waiting += [(child, place) for child in node.children]


def _surface(mesh: Any, place: np.ndarray) -> "pv.PolyData":
    """Return a mesh as a surface in its place.

    Args:
        mesh: The reader's mesh, of triangles.
        place: The matrix that places it.
    """
    import pyvista as pv

    def _rows(values: Any, width: int) -> np.ndarray:
        """Return a copy of the reader's flat numbers as rows."""
        return np.array(values, dtype="float32").reshape(-1, width)

    corners = np.array(mesh.indices, dtype="int64").reshape(-1, 3)
    surface = pv.PolyData.from_regular_faces(_rows(mesh.vertices, 3), corners)
    if mesh.normals is not None:
        surface.point_data.active_normals = _rows(mesh.normals, 3)
    surface = surface.transform(place, inplace=False)
    if mesh.texcoords:
        width = mesh.num_uv_components[0]
        surface.active_texture_coordinates = _rows(mesh.texcoords[0], width)[:, :2]
    if mesh.colors:
        paint = np.clip(_rows(mesh.colors[0], 4), 0, 1)
        surface.point_data[_PAINT] = np.round(paint * 255).astype("uint8")
    return surface


@dataclass(frozen=True)
class _Look:
    """How a material looks.

    Attributes:
        color: Its red, green and blue, from 0 to 1.
        opacity: How solid it is, from 0 to 1.
        texture: The picture on it, or `None`.
    """

    color: tuple[float, ...]
    opacity: float
    texture: Any

    @classmethod
    def all_of(cls, materials: list[dict[str, Any]], folder: Path) -> list["_Look"]:
        """Return the look of each of a model's materials, and say so when a picture cannot be shown.

        Args:
            materials: What the reader says about each.
            folder: Where the model's file is.
        """
        looks, lost = [], []
        for material in materials:
            written, texture = material.get("TEXTURE_BASE"), None
            if written:
                file = _picture(written, folder)
                try:
                    texture = None if file is None else _texture(file)
                except (OSError, RuntimeError, ValueError):
                    logger.debug("the picture %s cannot be read", file, exc_info=True)
                if texture is None:
                    lost.append(written)
            opacity = material.get("OPACITY", 1.0)
            looks.append(
                cls(
                    tuple(material.get("COLOR_DIFFUSE", (0.8, 0.8, 0.8))[:3]),
                    # Some programs write 0 for a solid material, and nobody draws one that cannot be seen.
                    float(opacity) if above_zero(opacity) else 1.0,
                    texture,
                )
            )
        if lost:
            logger.warning(
                "the model is drawn without %s: a picture is looked for beside the model's file, and one packed inside "
                "it cannot be read",
                ", ".join(map(repr, sorted(set(lost)))),
            )
        return looks

    def actor(self, surface: "pv.PolyData") -> "pv.Actor":
        """Return a surface drawn with this look.

        Args:
            surface: The surface, whose own vertex colours go before the material's.
        """
        import pyvista as pv

        mapper = pv.DataSetMapper(surface)
        painted = self.texture is None and _PAINT in surface.point_data
        mapper.scalar_visibility = painted
        if painted:
            mapper.scalar_map_mode = "point_field"
            mapper.array_name = _PAINT
            mapper.color_mode = "direct"
        # The picture carries the colour, and would be tinted by any other.
        color = "white" if self.texture is not None else self.color
        look = pv.Property(color=color, opacity=self.opacity, interpolation="Gouraud")
        actor = pv.Actor(mapper=mapper, prop=look)
        actor.texture = self.texture
        return actor


def _picture(written: str, folder: Path) -> Path | None:
    """Return the file of a picture a model names, or `None` when it is not there.

    Only the model's own folder and what the name says relative to it are looked at. A full path is the one of whoever
    made the model, and following it could reach for another computer on the network.

    Args:
        written: The name in the model, with either kind of slash.
        folder: Where the model's file is.
    """
    named = PureWindowsPath(written)
    places = [folder / named.name]
    if not named.anchor:
        places.insert(0, folder.joinpath(*named.parts))
    return next((place for place in places if place.is_file()), None)


def _texture(file: Path) -> "pv.Texture":
    """Read a picture to put on a surface.

    Args:
        file: The picture. TGA, which older models use a lot, is read by VTK itself, as PyVista leaves it out.

    Raises:
        OSError: when it is no picture.
    """
    import pyvista as pv

    if file.suffix.lower() != ".tga":
        return pv.read_texture(str(file))
    from vtkmodules.vtkIOImage import vtkTGAReader

    reader = vtkTGAReader()
    if not reader.CanReadFile(str(file)):
        raise OSError(f"{file} is no TGA picture")
    reader.SetFileName(str(file))
    reader.Update()
    return pv.Texture(pv.wrap(reader.GetOutput()))
