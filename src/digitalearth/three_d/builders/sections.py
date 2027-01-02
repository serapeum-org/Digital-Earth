"""SectionMixin — looking inside and across the ground: contour lines, block models, slices and curtains.

- :meth:`SectionMixin.contours` traces lines of equal value on a relief.
- :meth:`SectionMixin.blocks` draws a cube as solid cells, all of them or only some classes.
- :meth:`SectionMixin.slices` cuts a cube into parallel sheets, along an axis or along a path.
- :meth:`SectionMixin.curtain` hangs a section, measured or drawn, along a path.

The first draws a raster read through pyramids; the cubes are placed by
:class:`~digitalearth.three_d.builders.cubes.FieldCube`.
"""

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.levels import levels_every
from digitalearth.base.map_path import MapPath
from digitalearth.base.sources import Source, get_source
from digitalearth.base.spec import DEFAULT_BAND, Encoding, LayerSpec, Selection
from digitalearth.three_d.builders.cubes import FIELD, FieldCube, written_levels
from digitalearth.three_d.builders.terrain import (
    ELEVATION,
    _as_texture,
    _terrain_mesh,
)
from digitalearth.three_d.builders.vector import VALUE
from digitalearth.three_d.builders.volume import _transect_coords, reprojected_path
from digitalearth.three_d.core.base import classified_scalars
from digitalearth.three_d.core.layer import drawing_props
from digitalearth.three_d.core.placement import (
    FlatPlacement,
    placement_props,
    vertical_unit_scale,
)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["SectionMixin"]

#: The values a curtain carries, under this name.
SECTION = "section"
#: How many contour levels are drawn when none are asked for.
_LEVELS = 10
#: How far contour lines stand off the relief they are traced on, as a share of its height.
_CONTOUR_LIFT = 0.002


class SectionMixin(_MixinBase):
    """Adds :meth:`contours`, :meth:`blocks`, :meth:`slices` and :meth:`curtain` to a :class:`Scene3D`."""

    def contours(
        self,
        dataset: Any,
        *,
        levels: int | Sequence[float] | None = None,
        interval: float | None = None,
        filled: bool = False,
        band: int = DEFAULT_BAND,
        values: Any = None,
        location: str = "node",
        source_crs: Any = None,
        labels: bool = False,
        text_size: float = 11.0,
        color: Any = "#333333",
        cmap: Any = None,
        width: float = 1.5,
        drape: bool | str = False,
        offset: float | None = None,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Trace lines of equal value through a raster or a mesh, at the height of their value.

        Contours of an elevation raster therefore lie on its relief. For a quantity that is not a height, such as
        rainfall, pass `drape=True` to lay the lines on the terrain instead.

        Args:
            dataset: A pyramids `Dataset`, a path to one, a `Source`, a 2-D array, or a UGRID `Mesh2d` with `values`.
            levels: The values to trace, or how many to space evenly over the range. `None` is ten.
            interval: Trace every multiple of this value instead.
            filled: Not offered here: `terrain(bands=)` fills between levels on a relief.
            band: The 1-based band to trace.
            values: What to trace on a mesh: one number per node, or per triangle with `location="face"`, as
                :meth:`trimesh` takes them.
            location: Where the `values` sit, `"node"` or `"face"`. Those of faces are taken to the nodes first.
            source_crs: The CRS of the mesh, when it does not say.
            labels: Whether to write each level's value on its longest line.
            text_size: Size of those labels, in points.
            color: Colour of the lines and labels. Not used for the lines when `cmap` is given.
            cmap: Colour the lines by their value with this colormap.
            width: Line width in pixels.
            drape: `True` to lay the lines on the last terrain or mesh added, or the id of the one to follow.
            offset: How far above their ground to draw the lines: metres, or radii on a globe.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            ValueError: for a mesh without `values`, or `values` with a raster; for `filled=True`, for both `levels` and
                `interval`, or for an interval that crosses no level.

        Examples:
            - Trace a slope every 2 units:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.contours(np.tile(np.arange(7.0), (5, 1)), interval=2, name="lines")
                >>> sorted({round(float(v), 3) for v in scene.mesh_of("lines")["elevation"]})
                [2.0, 4.0]
                >>> scene.close()

                ```
        """
        if filled:
            raise ValueError(
                "contours(filled=True) is not drawn in 3-D; terrain(bands=n) fills between levels on a relief"
            )
        is_mesh = hasattr(dataset, "fan_triangles")
        if is_mesh != (values is not None):
            raise ValueError(
                "contours() needs values= to trace on a mesh, and takes none for a raster, which has its own"
            )
        if levels is not None and interval is not None:
            raise ValueError(
                f"contours() takes at most one of levels= or interval=; got levels={levels!r}, interval={interval!r}"
            )
        self._add_described_layer(
            kind="contours",
            data=dataset,
            name=name,
            visible=visible,
            selection=Selection(band=(band,)),
            encodings=None
            if cmap is None
            else {"color": Encoding.by_field("color", ELEVATION)},
            levels=levels
            if levels is None or isinstance(levels, int)
            else [float(v) for v in levels],
            interval=interval,
            **(
                {"values": values, "location": location, "source_crs": source_crs}
                if is_mesh
                else {}
            ),
            labels=bool(labels),
            text_size=float(text_size),
            color=color,
            cmap=cmap,
            width=float(width),
            **placement_props(drape, offset),
            **kwargs,
        )
        return self

    def blocks(
        self,
        data: Any,
        *,
        scheme: Any | None = "categorical",
        k: int = 5,
        cmap: Any = "viridis",
        keep: Sequence[Any] | None = None,
        between: tuple[float | None, float | None] | None = None,
        origin: tuple[float | None, ...] | None = None,
        spacing: tuple[float | None, ...] | None = None,
        levels: Any = None,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Draw a cube as solid blocks, coloured by class: a geological, soil or land-use model.

        Cells without a value are not drawn.

        Args:
            data: A 3-D `(level, row, column)` array, or a pyramids `DatasetCollection`.
            scheme: `"categorical"` for one colour per code, the name of a graduated scheme such as `"quantiles"`, or
                `None` for a continuous ramp.
            k: How many classes a graduated scheme cuts.
            cmap: The colours. A continuous colormap is swapped for a qualitative one when the scheme is categorical.
            keep: Draw only the cells holding one of these values, such as the codes of two rock types.
            between: Draw only the cells from the first value to the second. Either may be `None`.
            origin: World `(x, y, z)` of the cube's south-west-bottom corner, as :meth:`volume`.
            spacing: World size `(dx, dy, dz)` of a cell, as :meth:`volume`.
            levels: Where the levels are, in metres, when they are not evenly spaced, as :meth:`volume`.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`, such as `show_edges` and `opacity`.

        Returns:
            This scene.

        Examples:
            - Show only the second layer of a three-layer model:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> rock = np.repeat([1, 2, 3], 16).reshape(3, 4, 4)
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.blocks(rock, keep=[2], name="clay")
                >>> scene.mesh_of("clay").bounds[4:]
                (1.0, 2.0)
                >>> scene.close()

                ```
        """
        from digitalearth.three_d.legends.legend import color_scale

        values = _present(FieldCube.of(data).values)
        self._add_described_layer(
            kind="blocks",
            data=data,
            name=name,
            visible=visible,
            encodings={
                "color": Encoding(
                    channel="color",
                    field=FIELD,
                    scale=color_scale(values, scheme=scheme, k=k, cmap=cmap),
                )
            },
            scheme=scheme,
            k=k,
            cmap=cmap,
            keep=None if keep is None else [float(v) for v in keep],
            between=None if between is None else list(between),
            origin=origin,
            spacing=spacing,
            levels=written_levels(levels),
            **kwargs,
        )
        return self

    def slices(
        self,
        data: Any,
        *,
        axis: str = "z",
        count: int = 5,
        at: Sequence[float] | None = None,
        along: Any = None,
        along_crs: Any = None,
        cmap: Any = "viridis",
        origin: tuple[float | None, ...] | None = None,
        spacing: tuple[float | None, ...] | None = None,
        levels: Any = None,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Cut a cube into parallel sheets, or into sheets standing across a path.

        Args:
            data: A 3-D `(level, row, column)` array, or a pyramids `DatasetCollection`.
            axis: What the sheets are stacked along: `"x"`, `"y"` or `"z"`.
            count: How many sheets, spaced evenly.
            at: Where to cut along the axis, instead of `count` even places: the coordinates of the map along `"x"`
                and `"y"`, and heights along `"z"`. Those are in metres with `levels`, and otherwise in the units of
                `origin` and `spacing`.
            along: A path to stand the sheets across, such as a river: `(N, 2)` coordinates or a `FeatureCollection`
                whose first feature is the line. `axis` and `at` are not used with it.
            along_crs: What the coordinates of `along` are in, when it does not say.
            cmap: The colormap the sheets are coloured by.
            origin: World `(x, y, z)` of the cube's south-west-bottom corner, as :meth:`volume`.
            spacing: World size `(dx, dy, dz)` of a cell, as :meth:`volume`.
            levels: Where the levels are, in metres, when they are not evenly spaced, as :meth:`volume`.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            ValueError: for an unknown axis, a `count` below 1, or `at` together with `along`.

        Examples:
            - Three horizontal sheets:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.slices(np.random.default_rng(0).random((7, 5, 5)), count=3, name="s")
                >>> sorted({round(float(z), 3) for z in scene.mesh_of("s").points[:, 2]})
                [1.0, 3.0, 5.0]
                >>> scene.close()

                ```
            - One sheet 1500 metres up, on a map in degrees, where a metre is a small part of a unit:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True, crs=4326)
                >>> cube = np.random.default_rng(0).random((3, 5, 5))
                >>> place = {"origin": (5, 50, None), "spacing": (0.1, 0.1, None), "levels": [0, 1000, 3000]}
                >>> _ = scene.slices(cube, at=[1500], name="s", **place)
                >>> round(float(scene.mesh_of("s").points[0, 2]) * 111320)
                1500
                >>> scene.close()

                ```
        """
        cuts = written_cuts("slices", axis, count, at, along, along_crs)
        self._add_described_layer(
            kind="slices",
            data=data,
            name=name,
            visible=visible,
            encodings={"color": Encoding.by_field("color", FIELD)},
            **cuts,
            cmap=cmap,
            origin=origin,
            spacing=spacing,
            levels=written_levels(levels),
            **kwargs,
        )
        return self

    def curtain(
        self,
        path: Any,
        section: Any,
        *,
        top: float | Sequence[float],
        bottom: float | Sequence[float] = 0.0,
        path_crs: Any = None,
        cmap: Any = "viridis",
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Hang a section along a path, like a curtain: a radar or seismic profile, or a scanned geological section.

        The line, the heights and a section given as an array are kept by this scene until it is closed. So
        another scene can draw this scene's `figure_spec` only while this one is open, also when the section is
        a picture file.

        Args:
            path: Where it hangs: `(N, 2)` coordinates or a `FeatureCollection` whose first feature is the line.
            section: What hangs there. A 2-D array of values, whose first row is the top and whose first column is the
                start of the path; or a picture, as a path to an image file or an `(H, W, 3)` or `(H, W, 4)` array.
            top: Height of the upper edge, in metres: one number, or several spread evenly along the path, such as the
                ground above a borehole line.
            bottom: Height of the lower edge, likewise.
            path_crs: What the coordinates of `path` are in, when it does not say.
            cmap: The colormap values are coloured by.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            ValueError: when the path has fewer than two points.

        Examples:
            - A profile 2 km long and 100 m deep:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.curtain([(0, 0), (2000, 0)], np.zeros((10, 40)), top=0, bottom=-100, name="radar")
                >>> scene.mesh_of("radar").bounds[4:]
                (-100.0, 0.0)
                >>> scene.close()

                ```
            - The figure is drawn by another scene while the first is open:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> first = Scene3D(off_screen=True)
                >>> _ = first.curtain([(0, 0), (2000, 0)], np.zeros((10, 40)), top=0, bottom=-100, name="radar")
                >>> second = Scene3D.from_figure(first.figure_spec, off_screen=True)
                >>> second.mesh_of("radar").bounds[:2]
                (0.0, 2000.0)
                >>> first.close()
                >>> second.close()

                ```

        See Also:
            from_figure: draws a figure into a new scene, and says what that needs.
        """
        coords, crs = _transect_coords(path, path_crs, "curtain")
        picture = _is_picture(section)
        self._add_described_layer(
            kind="curtain",
            name=name,
            visible=visible,
            encodings=None
            if picture
            else {"color": Encoding.by_field("color", SECTION)},
            path=coords[:, :2],
            path_crs=crs,
            section=os.fspath(section)
            if isinstance(section, (str, os.PathLike))
            else np.asarray(getattr(section, "values", section)),
            top=np.atleast_1d(np.asarray(top, dtype="float64")),
            bottom=np.atleast_1d(np.asarray(bottom, dtype="float64")),
            cmap=cmap,
            **kwargs,
        )
        return self


def _present(values: np.ndarray) -> np.ndarray:
    """Return a cube's values without the missing ones, as integers when they are codes.

    Args:
        values: The cube's values, with missing cells as NaN.
    """
    present = values[np.isfinite(values)]
    codes = present.astype("int64")
    return codes if np.array_equal(codes, present) else present


def _is_picture(section: Any) -> bool:
    """Whether a curtain is a picture rather than values: an image file, or an array with a colour axis.

    Args:
        section: What the caller hung.
    """
    if isinstance(section, (str, os.PathLike)):
        return True
    return np.ndim(getattr(section, "values", section)) == 3


def _contour_levels(
    values: np.ndarray, levels: Any, interval: float | None
) -> list[float]:
    """Return the values to trace.

    Args:
        values: The raster's values.
        levels: The levels themselves, how many to space evenly, or `None` for the default number.
        interval: The spacing between levels, or `None`.
    """
    if interval is not None:
        return levels_every(values, interval)
    if levels is None or isinstance(levels, int):
        count = _LEVELS if levels is None else levels
        ends = np.linspace(np.nanmin(values), np.nanmax(values), count + 2)
        return [float(v) for v in ends[1:-1]]
    return [float(v) for v in levels]


def _level_labels(lines: Any) -> tuple[np.ndarray, list[str]]:
    """Return one label per level, at the middle of its longest line.

    Args:
        lines: The contour lines, holding each point's level.

    Returns:
        The `(N, 3)` anchors and their texts.
    """
    longest: dict[float, np.ndarray] = {}
    values = np.asarray(lines[ELEVATION])
    strips = lines.strip(join=True, max_length=100_000)
    offset, cells = 0, strips.lines
    while offset < len(cells):
        ids = cells[offset + 1 : offset + 1 + cells[offset]]
        offset += len(ids) + 1
        level = round(float(values[ids[0]]), 6)
        if len(ids) > len(longest.get(level, ())):
            longest[level] = ids
    anchors = [strips.points[ids[len(ids) // 2]] for ids in longest.values()]
    return np.asarray(anchors, dtype="float64"), [f"{level:g}" for level in longest]


def _raster_relief(scene: Any, data: Any, band: int) -> Any:
    """Return a raster as the surface its contours are traced on, or `None` when it holds no value.

    Args:
        scene: The scene being drawn into.
        data: The raster.
        band: The 1-based band to trace.
    """
    placed = scene._place(data, layer="contours")
    src = placed if isinstance(placed, Source) else get_source(placed, band=band)
    assert src.z is not None  # a raster always has values
    values = np.asarray(src.z.values, dtype="float64")
    if not np.isfinite(values).any():
        return None
    units_crs = src.crs if scene.display_crs is None else scene.display_crs
    return _terrain_mesh(
        values, src.x.values, src.y.values, vertical_unit_scale(units_crs)
    ).extract_surface(algorithm="dataset_surface")


def _mesh_relief(scene: Any, mesh: Any, props: dict[str, Any]) -> Any:
    """Return a mesh lifted to its values, as `trimesh(relief=True)` draws it, or `None` when no triangle has any.

    Args:
        scene: The scene being drawn into.
        mesh: The mesh.
        props: The layer's properties, out of which the values are taken.

    Returns:
        The surface, with its heights in the array it is coloured by, or `None`.

    Raises:
        ValueError: when there is another number of values than nodes or triangles.
    """
    from digitalearth.three_d.builders.mesh import (
        _face_values_to_nodes,
        _mesh_surface,
        check_mesh_values,
    )

    values = np.asarray(props.pop("values"), dtype="float64")
    location, crs = props.pop("location"), props.pop("source_crs")
    check_mesh_values(mesh, values, location)
    if location == "face":
        values = _face_values_to_nodes(mesh, values)
    surface = _mesh_surface(scene, mesh, values, values, "node", crs)
    if surface is not None:
        # Taking the array off and putting it back under the other name leaves PyVista reading memory that was freed.
        surface.rename_array(VALUE, ELEVATION)
    return surface


def draw_contours(scene: Any, data: Any, layer: LayerSpec) -> tuple[Any, Any] | None:
    """Trace the lines a `contours` layer describes and draw them.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: a raster, a `Source` or a 2-D array.
        layer: The layer's description, whose props carry the levels and the style.

    Returns:
        The `(lines, actor)` pair, or `None` when no level is crossed and the scene is not `strict`.
    """
    import pyvista as pv

    from digitalearth.three_d.decoration.decoration import _add_labels

    props = drawing_props(layer.symbology.props)
    levels, interval = props.pop("levels", None), props.pop("interval", None)
    labels, text_size = props.pop("labels", False), props.pop("text_size", 11.0)
    color, cmap = props.pop("color", None), props.pop("cmap", None)
    width = props.pop("width", 1.5)
    band = layer.selection.band[0] if layer.selection.band else 1
    relief = (
        _raster_relief(scene, data, band)
        if "values" not in props
        else _mesh_relief(scene, data, props)
    )
    if relief is None:
        scene._skip_empty("contours", "there is no finite value to trace")
        return None
    values = np.asarray(relief[ELEVATION], dtype="float64")
    lines = relief.contour(_contour_levels(values, levels, interval), scalars=ELEVATION)
    if lines.n_points:
        placement = scene.renderer.placement_for(layer)
        # A line on the relief it was traced from would flicker into it.
        lift = (
            (relief.bounds[5] - relief.bounds[4]) * _CONTOUR_LIFT
            if isinstance(placement, FlatPlacement)
            and layer.symbology.props.get("offset") is None
            else 0.0
        )
        points = placement.points(np.asarray(lines.points), lift)
        standing = np.isfinite(points).all(axis=1)
        lines.points = np.where(standing[:, None], points, 0.0)
        if not standing.all():
            lines = lines.extract_points(
                standing, adjacent_cells=False
            ).extract_surface(algorithm="dataset_surface")
    if not lines.n_cells:
        scene._skip_empty("contours", "no level crosses the raster")
        return None
    style = {"color": color} if cmap is None else {"scalars": ELEVATION, "cmap": cmap}
    if cmap is None:
        props.setdefault("scalars", None)
    actor = scene.plotter.add_mesh(lines, line_width=width, **style, **props)
    if labels:
        anchors, texts = _level_labels(lines)
        scene.renderer.accompany(
            layer,
            _add_labels(
                scene,
                layer,
                pv.PolyData(anchors),
                texts,
                show_points=False,
                font_size=int(text_size),
                text_color=color,
                shape=None,
            ),
        )
    return lines, actor


def draw_blocks(scene: Any, data: Any, layer: LayerSpec) -> tuple[Any, Any] | None:
    """Draw the cells a `blocks` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: a 3-D cube, or a pyramids collection holding one.
        layer: The layer's description, whose props carry the classes and which cells to keep.

    Returns:
        The `(blocks, actor)` pair, or `None` when no cell is kept and the scene is not `strict`.
    """
    props = drawing_props(layer.symbology.props)
    scheme, k, cmap = (props.pop(key) for key in ("scheme", "k", "cmap"))
    keep, between = props.pop("keep", None), props.pop("between", None)
    props.pop("origin", None)
    props.pop("spacing", None)
    props.pop("levels", None)
    grid = FieldCube.for_layer(scene, data, layer).cells()
    values = np.asarray(grid.cell_data[FIELD])
    shown = np.isfinite(values)
    if keep is not None:
        shown &= np.isin(values, keep)
    if between is not None:
        low, high = between
        shown &= values >= (-np.inf if low is None else low)
        shown &= values <= (np.inf if high is None else high)
    if not shown.any():
        scene._skip_empty("blocks", "no cell holds a value to draw")
        return None
    encoding = layer.symbology.encodings.get("color")
    style = classified_scalars(
        _present(values),
        scheme=scheme,
        k=k,
        cmap=cmap,
        scale=None if encoding is None else encoding.scale,
    )
    if scheme is None:
        props.setdefault("clim", (np.nanmin(values), np.nanmax(values)))
    # Classified over the whole model, so a rock keeps its colour whichever ones are shown.
    colours = np.full(len(values), np.nan)
    colours[np.isfinite(values)] = style.pop("scalars")
    grid.cell_data[FIELD] = colours
    # Only the outside of the shown cells can be seen, and it is a small part of a large model.
    blocks = grid.extract_cells(shown).extract_surface(algorithm="dataset_surface")
    return blocks, scene.plotter.add_mesh(blocks, scalars=FIELD, **style, **props)


def written_cuts(
    caller: str, axis: str, count: int, at: Any, along: Any, along_crs: Any
) -> dict[str, Any]:
    """Return the properties that record where a cube is cut.

    Args:
        caller: The verb, for the refusals.
        axis: What the cuts are stacked along.
        count: How many there are.
        at: Where along the axis, or `None`.
        along: A path to stand them across, or `None`.
        along_crs: What the path is in, when it does not say.

    Raises:
        ValueError: for an unknown axis, a `count` below 1, or `at` together with `along`.
    """
    if axis not in ("x", "y", "z"):
        raise ValueError(f"{caller}(axis=) is 'x', 'y' or 'z', got {axis!r}")
    if count < 1:
        raise ValueError(f"{caller}(count=) is at least 1, got {count!r}")
    if at is not None and along is not None:
        raise ValueError(f"{caller}() takes at= or along=, not both")
    path, crs = (
        (None, None) if along is None else _transect_coords(along, along_crs, caller)
    )
    return {
        "axis": axis,
        "count": int(count),
        "at": None if at is None else [float(v) for v in at],
        "along": path,
        "along_crs": crs,
    }


def cut_planes(
    scene: Any, grid: Any, props: dict[str, Any]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the planes a layer cuts a cube with, each as its normal and a point on it.

    Args:
        scene: The scene being drawn into.
        grid: The cube.
        props: The layer's properties, out of which what :func:`written_cuts` stored is taken.

    Returns:
        One `(normal, point)` pair for each sheet, in the units the cube is drawn in.
    """
    axis, count, at = (props.pop(key) for key in ("axis", "count", "at"))
    along, along_crs = props.pop("along", None), props.pop("along_crs", None)
    if along is not None:
        path = MapPath(reprojected_path(scene, along, along_crs))
        return [path.across((i + 0.5) / count) for i in range(count)]
    index = "xyz".index(axis)
    low, high = grid.bounds[2 * index : 2 * index + 2]
    places = low + (np.arange(count) + 0.5) / count * (high - low)
    middle, normal = np.array(grid.center), np.eye(3)[index]
    cuts = []
    if at is not None:
        # Heights are given in metres, as the levels are, also where the map is in degrees (#904). A cube without
        # levels is drawn in the units of its origin and spacing, and so are the places in it.
        metres = axis == "z" and props.get("levels") is not None
        places = np.asarray(at) * (
            vertical_unit_scale(scene.display_crs) if metres else 1.0
        )
    for place in places:
        middle[index] = place
        cuts.append((normal, middle.copy()))
    return cuts


def draw_slices(scene: Any, data: Any, layer: LayerSpec) -> tuple[Any, Any] | None:
    """Cut the sheets a `slices` layer describes and draw them.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: a 3-D cube, or a pyramids collection holding one.
        layer: The layer's description, whose props say where to cut.

    Returns:
        The `(sheets, actor)` pair, or `None` when no cut meets the cube and the scene is not `strict`.
    """
    import pyvista as pv

    props = drawing_props(layer.symbology.props)
    grid = FieldCube.for_layer(scene, data, layer).nodes()
    cuts = cut_planes(scene, grid, props)
    for placed in ("origin", "spacing", "levels"):
        props.pop(placed, None)
    sheets = [grid.slice(normal=normal, origin=place) for normal, place in cuts]
    sheets = [sheet for sheet in sheets if sheet.n_points]
    if not sheets:
        scene._skip_empty("slices", "no cut meets the cube")
        return None
    merged = pv.MultiBlock(sheets).combine()
    props.setdefault("nan_opacity", 0.0)
    return merged, scene.plotter.add_mesh(merged, scalars=FIELD, **props)


def draw_curtain(scene: Any, _data: Any, layer: LayerSpec) -> tuple[Any, Any]:
    """Hang the section a `curtain` layer describes along its path.

    Args:
        scene: The scene being drawn into.
        _data: The source slot every drawer takes, unread here: the section is on the layer.
        layer: The layer's description, whose props carry the path, the section and its edges.

    Returns:
        The `(curtain, actor)` pair.
    """
    import pyvista as pv

    props = drawing_props(layer.symbology.props)
    coords, crs = np.asarray(props.pop("path")), props.pop("path_crs", None)
    section = props.pop("section")
    top, bottom = np.asarray(props.pop("top")), np.asarray(props.pop("bottom"))
    cmap = props.pop("cmap", None)
    if scene.display_crs is None and crs is not None:
        scene.display_crs = crs
    path = MapPath(reprojected_path(scene, coords, crs))
    picture = _is_picture(section)
    rows, columns = (2, 2) if picture else np.shape(section)
    # Every column of the section, every height given for an edge, and every corner of the path gets its own place.
    steps = [np.linspace(0, 1, max(n, 2)) for n in (columns, len(top), len(bottom))]
    along = np.unique(np.concatenate([*steps, path.fractions]))
    heights = [
        np.interp(along, np.linspace(0, 1, len(edge)), edge) for edge in (top, bottom)
    ]
    down = np.linspace(0, 1, max(rows, 2))[:, None]
    z = heights[0] * (1 - down) + heights[1] * down
    x, y = (np.tile(part, (len(z), 1)) for part in path.at(along).T)
    curtain = pv.StructuredGrid(x, y, z * vertical_unit_scale(scene.display_crs))
    if picture:
        u, v = np.broadcast_arrays(along, 1 - down)
        curtain.active_texture_coordinates = np.column_stack(
            [u.ravel(order="F"), v.ravel(order="F")]
        )
        return curtain, scene.plotter.add_mesh(
            curtain, texture=_as_texture(section), **props
        )
    values = np.asarray(section, dtype="float64")
    if len(values) == 1:
        values = np.repeat(values, 2, axis=0)
    at_columns = np.linspace(0, 1, max(columns, 2))
    if columns == 1:
        values = np.repeat(values, 2, axis=1)
    hung = np.array([np.interp(along, at_columns, row) for row in values])
    curtain.point_data[SECTION] = hung.ravel(order="F")
    props.setdefault("nan_opacity", 0.0)
    return curtain, scene.plotter.add_mesh(curtain, scalars=SECTION, cmap=cmap, **props)
