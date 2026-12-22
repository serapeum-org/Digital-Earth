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
        mesh = scene.mesh_of(layer)
        if mesh is None or not hasattr(mesh, "extract_surface") or not mesh.n_cells:
            raise ValueError(f"layer {layer!r} has no surface to write")
        surface = mesh.extract_surface(algorithm="dataset_surface")
        if surface.n_faces_strict:
            surface = surface.triangulate()
        elif self.colours is None:
            raise ValueError(
                f"layer {layer!r} has points or lines and no surface, which is all a {path.suffix} file can hold; "
                ".ply and .vtp can hold them"
            )
        if self.colours == "data":
            surface.save(path, **kwargs)
            return
        painted = _painted(scene.actor_of(layer), surface)
        if painted is not None and self.colours is None:
            logger.warning(
                "%s files hold no colours, so those of layer %r are left out; .ply and .vtp keep them",
                path.suffix,
                layer,
            )
        if painted is not None and self.colours == "rgb":
            kwargs.setdefault("texture", painted)
        surface.clear_data()
        surface.save(path, **kwargs)


def _painted(actor: Any, surface: Any) -> np.ndarray | None:
    """Return the colour each vertex of a layer is drawn in, or `None` when it is all one colour.

    Args:
        actor: The layer's actor, whose mapper holds the colours.
        surface: Its surface, holding the layer's arrays.
    """
    import pyvista as pv

    mapper = actor.mapper
    name = mapper.array_name
    if not mapper.scalar_visibility or name not in surface.array_names:
        return None
    if name in surface.cell_data:
        surface = surface.cell_data_to_point_data()
    values = np.asarray(surface.point_data[name])
    if values.ndim == 2:
        return values[:, :3].astype("uint8")
    painted = mapper.lookup_table.map_value
    table = {value: painted(float(value))[:3] for value in np.unique(values)}
    rgb = (
        np.array([table[value] for value in values])
        if len(values)
        else np.empty((0, 3))
    )
    assert isinstance(surface, pv.PolyData)
    return (np.round(rgb * 255) if rgb.max(initial=0) <= 1 else rgb).astype("uint8")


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
