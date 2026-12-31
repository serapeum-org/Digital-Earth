"""Exporters — how a scene is written to a file that holds its geometry, one class per way of writing.

:data:`EXPORTERS` maps each file ending to the object that writes it, which is what
:meth:`~digitalearth.three_d.core.base.Scene3DBase.save` looks its path up in. Another format is another entry.
"""

import base64
import json
import logging
import struct
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from digitalearth.three_d.core.actors import without_gaps

__all__ = [
    "EXPORTERS",
    "Exporter",
    "GeometryExporter",
    "GlbExporter",
    "PlotterExporter",
]

logger = logging.getLogger(__name__)


class Exporter(ABC):
    """Writes a scene, or a part of it, to a file."""

    @abstractmethod
    def write(self, scene: Any, path: Path, **kwargs: Any) -> None:
        """Write the file.

        Args:
            scene: The scene.
            path: Where to write it.
            **kwargs: What the caller of `save()` added.
        """


class PlotterExporter(Exporter):
    """Writes the whole scene with one of PyVista's own exporters.

    Args:
        method: The name of the `pyvista.Plotter` method.
    """

    def __init__(self, method: str) -> None:
        """Remember which method writes this format."""
        self.method = method

    def write(self, scene: Any, path: Path, **kwargs: Any) -> None:
        """Write the scene.

        Args:
            scene: The scene.
            path: Where to write it.
            **kwargs: Forwarded to PyVista's exporter.

        Raises:
            ValueError: when the installed PyVista has no such exporter.
        """
        exporter = getattr(scene.plotter, self.method, None)
        if exporter is None:
            import pyvista as pv

            raise ValueError(
                f"the installed pyvista ({pv.__version__}) has no Plotter.{self.method}, so {path.suffix!r} cannot be "
                "exported"
            )
        if path.suffix.lower() == ".vtksz":
            scene.name_what_no_page_shows()
        exporter(str(path), **kwargs)


class GlbExporter(Exporter):
    """Writes the whole scene as one binary glTF file, which viewers and web pages open directly."""

    def write(self, scene: Any, path: Path, **kwargs: Any) -> None:
        """Write the scene.

        Args:
            scene: The scene.
            path: Where to write it.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.export_gltf`.
        """
        with tempfile.TemporaryDirectory() as folder:
            text = Path(folder) / "scene.gltf"
            scene.plotter.export_gltf(str(text), **{**kwargs, "inline_data": True})
            path.write_bytes(packed_glb(json.loads(text.read_text(encoding="utf-8"))))


def packed_glb(document: dict[str, Any]) -> bytes:
    """Pack a glTF document whose buffers are written inside it into one binary file.

    A `.glb` may hold one buffer, where VTK writes one for each array, so they are joined and every view is moved to
    where its bytes now are.

    Args:
        document: The document, whose buffers are base64 data URIs.

    Returns:
        The file's bytes.

    Examples:
        - The joined buffer starts on a multiple of four, as the format asks:
            ```python
            >>> import base64
            >>> from digitalearth.three_d.render.exporters import packed_glb
            >>> uri = "data:application/octet-stream;base64," + base64.b64encode(b"abcde").decode()
            >>> buffers = [{"uri": uri, "byteLength": 5}, {"uri": uri, "byteLength": 5}]
            >>> views = [{"buffer": 0, "byteLength": 5}, {"buffer": 1, "byteLength": 5}]
            >>> file = packed_glb({"buffers": buffers, "bufferViews": views})
            >>> file[:4], len(file) % 4, file.count(b"abcde")
            (b'glTF', 0, 2)

            ```
    """
    joined, starts = bytearray(), []
    for buffer in document.get("buffers", []):
        starts.append(len(joined))
        joined += base64.b64decode(buffer["uri"].partition(",")[2])
        joined += b"\0" * (-len(joined) % 4)
    views = [
        {
            **view,
            "buffer": 0,
            "byteOffset": starts[view["buffer"]] + view.get("byteOffset", 0),
        }
        for view in document.get("bufferViews", [])
    ]
    packed = {
        **document,
        "bufferViews": views,
        "buffers": [{"byteLength": len(joined)}],
    }
    text = json.dumps(packed, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    chunks = struct.pack("<I4s", len(text), b"JSON") + text
    chunks += struct.pack("<I4s", len(joined), b"BIN\0") + bytes(joined)
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


class GeometryExporter(Exporter):
    """Writes one layer's surface, for a 3-D printer, a mesh tool or another PyVista program.

    Args:
        colours: How the format keeps colours: `"data"` for the values themselves, `"rgb"` for a colour per vertex, or
            `None` for not at all.
    """

    def __init__(self, colours: str | None) -> None:
        """Remember what the format can hold."""
        self.colours = colours

    def write(
        self, scene: Any, path: Path, *, layer: str | None = None, **kwargs: Any
    ) -> None:
        """Write the surface, in the scene's coordinates and without its vertical exaggeration.

        Args:
            scene: The scene.
            path: Where to write it.
            layer: The layer to write. It can be left out when the scene has one.
            **kwargs: Forwarded to :meth:`pyvista.PolyData.save`.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when it is not clear which layer is meant, or the layer has no surface.
        """
        if layer is None:
            if len(scene.layer_ids) != 1:
                raise ValueError(
                    f"a {path.suffix} file holds one layer; say which with layer=, from {scene.layer_ids}"
                )
            layer = scene.layer_ids[0]
        surface = self._writable(scene.mesh_of(layer), layer, path.suffix)
        if self.colours == "data":
            surface.save(path, **kwargs)
            return
        actor = scene.actor_of(layer)
        coloured = _coloured_by(actor, surface)
        if coloured is not None and self.colours is None:
            logger.warning(
                "%s files hold no colours, so those of layer %r are left out; .ply and .vtp keep them",
                path.suffix,
                layer,
            )
        if coloured is not None and self.colours == "rgb":
            kwargs.setdefault("texture", _painted(actor, surface, coloured))
        surface.clear_data()
        surface.save(path, **kwargs)

    def _writable(self, mesh: Any, layer: str, suffix: str) -> Any:
        """Return what is written of a layer: its surface in triangles, or its lines or points where they fit.

        Args:
            mesh: What the layer drew.
            layer: The layer, for a refusal.
            suffix: The file's ending, for a refusal.

        Returns:
            A mesh of triangles only, of lines only or of points only.

        Raises:
            ValueError: when there is nothing to write, or nothing the file can hold.
        """
        surface = None
        if mesh is not None and hasattr(mesh, "extract_surface"):
            surface = without_gaps(mesh).extract_surface(algorithm="dataset_surface")
        if surface is None or not surface.n_cells:
            raise ValueError(f"layer {layer!r} has no surface to write")
        if surface.n_faces:
            return surface.triangulate()
        held, others = "points", ".ply and .vtp"
        if surface.n_lines:
            held, others = "lines", ".vtp"
        if suffix not in others:
            raise ValueError(
                f"layer {layer!r} has {held} and no surface, and a {suffix} file cannot hold {held}; {others} can"
            )
        return surface


def _coloured_by(actor: Any, surface: Any) -> str | None:
    """Return the array a layer is coloured by, or `None` when it is all one colour.

    Args:
        actor: The layer's actor.
        surface: Its surface, holding the layer's arrays.
    """
    mapper = actor.mapper
    shown = mapper.scalar_visibility and mapper.array_name in surface.array_names
    return mapper.array_name if shown else None


def _painted(actor: Any, surface: Any, name: str) -> np.ndarray:
    """Return the colour each vertex of a layer is drawn in.

    Args:
        actor: The layer's actor, whose lookup table holds the colours.
        surface: Its surface.
        name: The array it is coloured by.
    """
    if name in surface.cell_data:
        surface = surface.cell_data_to_point_data()
    values = np.asarray(surface.point_data[name])
    if values.ndim == 2:
        return values[:, :3].astype("uint8")
    table = actor.mapper.lookup_table
    painted = np.empty((len(values), 3), dtype="uint8")
    known = np.isfinite(values)
    painted[~known] = _rgb(table.nan_color)
    if known.any():
        distinct, place = np.unique(values[known], return_inverse=True)
        painted[known] = np.array(
            [_rgb(table.map_value(float(value))) for value in distinct]
        )[place]
    return painted


def _rgb(color: Any) -> tuple[int, int, int]:
    """Return a colour's red, green and blue, from 0 to 255.

    Args:
        color: Anything PyVista takes for a colour.
    """
    import pyvista as pv

    red, green, blue = pv.Color(color).int_rgb
    return red, green, blue


#: Who writes each file ending.
EXPORTERS: Mapping[str, Exporter] = MappingProxyType(
    {
        ".glb": GlbExporter(),
        ".gltf": PlotterExporter("export_gltf"),
        ".obj": PlotterExporter("export_obj"),
        ".vrml": PlotterExporter("export_vrml"),
        ".wrl": PlotterExporter("export_vrml"),
        ".vtksz": PlotterExporter("export_vtksz"),
        ".ply": GeometryExporter("rgb"),
        ".stl": GeometryExporter(None),
        ".vtp": GeometryExporter("data"),
    }
)
