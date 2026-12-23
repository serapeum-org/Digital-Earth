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

#: The number Assimp gives the base colour of newer materials, which the reader passes on without a name for it.
_BASE_COLOUR = 12

#: Turns y up, which is how the reader hands over every FBX and COLLADA model, into z up. A 3MF is z up already.
_UPRIGHT = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])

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

    Animations are left out, and so are pictures packed inside the file, which the reader does not hand over.

    Args:
        path: The model's file.

    Returns:
        The actors, in metres and with z up. Empty when the model has no surface.

    Raises:
        FileNotFoundError: when there is no such file.
        ImportError: when the `models` extra is not installed.
        ValueError: when the file is no such model, or an empty one, or has loose lines the reader stumbles over.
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
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"the model at {path!r} {_reason(error, path)}") from error
    folder = Path(path).parent
    looks = [_Look.of(material, reader, folder) for material in model.materials]
    actors, lost = [], set()
    for mesh, place in _placed(model, _to_scene(path)):
        if mesh.num_faces and mesh.num_indices == 3 * mesh.num_faces:
            look = looks[mesh.material_index]
            surface = _surface(mesh, place, look.coordinates)
            actors.append(look.actor(surface))
            if look.picture and not look.covers(surface):
                lost.add(look.picture)
    if lost:
        logger.warning(
            "the model is drawn without %s: a picture has to be beside the model's file, not packed inside it, and the "
            "surface has to say where it goes",
            ", ".join(map(repr, sorted(lost))),
        )
    return actors


def _reason(error: Exception, path: str) -> str:
    """Say why a model could not be read, in words that hold.

    The reader's own can be about a file before this one, so they are only looked at for the one thing they are sure of.

    Args:
        error: What the reader raised.
        path: The model's file.
    """
    if "triangulated" in str(error):
        return "holds loose lines or edges, which the reader cannot pass over; export it without them"
    if isinstance(error, OSError):
        return "cannot be opened: on Windows the reader needs a folder with a plain ASCII name for a copy"
    return f"is no {Path(path).suffix.lower()} model the reader understands, or it is empty"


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
    # The usual place for a copy can hold the user's name, and with it the letters this is about.
    places = [tempfile.gettempdir(), *map(os.environ.get, ("PUBLIC", "ProgramData"))]
    plain = [p for p in places if p and p.isascii() and os.access(p, os.W_OK)]
    with tempfile.TemporaryDirectory(dir=(plain or places)[0]) as folder:
        copy = Path(folder, "model" + Path(path).suffix.lower())
        if surfaces == text:
            shutil.copyfile(path, copy)
        else:
            copy.write_bytes(surfaces)
        yield str(copy)


def _to_scene(path: str) -> np.ndarray:
    """Return the matrix from the coordinates the reader gives a model to metres with z up.

    The reader turns FBX and COLLADA into metres with y up, whatever they were, and leaves a 3MF as it is written.

    Args:
        path: The model's file.
    """
    if Path(path).suffix.lower() != ".3mf":
        return _UPRIGHT
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".model"))
        with archive.open(name) as part:
            head = part.read(4096).decode("utf-8", "replace")
    said = re.search(r"<model\b[^>]*?\sunit\s*=\s*[\"'](\w+)", head)
    unit = _METRES.get(said[1] if said else "millimeter", 1e-3)
    return np.diag([unit, unit, unit, 1.0])


def _placed(model: Any, to_scene: np.ndarray) -> Iterator[tuple[Any, np.ndarray]]:
    """Yield every mesh of a model with the 4 by 4 matrix that places it, once for each time it is used.

    Args:
        model: What the reader returned.
        to_scene: The matrix from the model's coordinates to the scene's.
    """
    waiting = [(model.root_node, to_scene)]
    while waiting:
        node, above = waiting.pop()
        place = above @ np.array(node.transformation, dtype="float64")
        for index in node.mesh_indices:
            yield model.meshes[index], place
        waiting += [(child, place) for child in node.children]


def _surface(mesh: Any, place: np.ndarray, coordinates: int) -> "pv.PolyData":
    """Return a mesh as a surface in its place.

    Args:
        mesh: The reader's mesh, of triangles.
        place: The matrix that places it.
        coordinates: Which of its sets of picture coordinates to use, when it has more than one.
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
        used = coordinates if coordinates < len(mesh.texcoords) else 0
        places = _rows(mesh.texcoords[used], mesh.num_uv_components[used])
        surface.active_texture_coordinates = places[:, :2]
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
        picture: The name of the picture that gives it its colour, or `None`.
        texture: That picture, or `None` when it cannot be read.
        coordinates: Which set of a surface's picture coordinates the picture is laid out by.
    """

    color: tuple[float, ...]
    opacity: float
    picture: str | None
    texture: Any
    coordinates: int

    @classmethod
    def of(cls, material: dict[str, Any], reader: Any, folder: Path) -> "_Look":
        """Return the look of a material.

        Args:
            material: What the reader says about it.
            reader: The reader, which numbers the uses a picture can have.
            folder: Where the model's file is.
        """
        # A bump, gloss or glow map is a picture too, and is not what colour the surface has.
        pictures = material.get("TEXTURES") or {}
        named = pictures.get(reader.TextureType_DIFFUSE) or pictures.get(_BASE_COLOUR)
        picture, texture = named[0] if named else None, None
        file = _picture(picture, folder) if picture else None
        if file is not None:
            try:
                texture = _texture(file)
            except (OSError, RuntimeError, ValueError):
                logger.debug("the picture %s cannot be read", file, exc_info=True)
        color = np.clip(material.get("COLOR_DIFFUSE", (0.8, 0.8, 0.8))[:3], 0, 1)
        opacity = material.get("OPACITY", 1.0)
        return cls(
            tuple(color.tolist()),
            # Some programs write 0 for a solid material, and nobody draws one that cannot be seen.
            float(opacity) if above_zero(opacity) else 1.0,
            picture,
            texture,
            # The reader keeps this for the last picture only, so with several it may be about another one.
            int(material.get("UVWSRC_BASE", 0)) if len(pictures) == 1 else 0,
        )

    def covers(self, surface: "pv.PolyData") -> bool:
        """Return whether the picture can be put on a surface.

        Args:
            surface: The surface, which has to say where on the picture each corner is.
        """
        placed = surface.active_texture_coordinates is not None
        return self.texture is not None and placed

    def actor(self, surface: "pv.PolyData") -> "pv.Actor":
        """Return a surface drawn with this look.

        Args:
            surface: The surface, whose own vertex colours go before the material's.
        """
        import pyvista as pv

        covered = self.covers(surface)
        painted = not covered and _PAINT in surface.point_data
        mapper = pv.DataSetMapper(surface)
        mapper.scalar_visibility = painted
        if painted:
            mapper.scalar_map_mode = "point_field"
            mapper.array_name = _PAINT
            mapper.color_mode = "direct"
        # The picture carries the colour, and would be tinted by any other.
        color = "white" if covered else self.color
        look = pv.Property(color=color, opacity=self.opacity, interpolation="Gouraud")
        actor = pv.Actor(mapper=mapper, prop=look)
        if covered:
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
