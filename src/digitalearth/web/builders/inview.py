"""InViewMixin — files too large for a page, drawn as coarse as the page needs and as fine as the viewer looks.

A page gets a coarse copy of the whole file. In a notebook Python also listens to where the viewer looks: each time the
map comes to rest, the part in view is read again in more detail and sent. A saved page has no Python, and keeps the
coarse copy.

pyramids reads the rasters and `pointclouds` the point clouds. The browser needs no library for either.
"""

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from os import PathLike, fspath
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.arrays import missing_value, read_masked_band
from digitalearth.base.ask import UNSET, Ask, Maybe
from digitalearth.base.crs import declared_crs, is_geographic
from digitalearth.base.sources import get_source
from digitalearth.base.spec import (
    DEFAULT_BAND,
    Bounds,
    Encoding,
    LayerSpec,
    Scale,
    Symbology,
    Viewport,
)
from digitalearth.web.builders.columns import packed_array
from digitalearth.web.builders.deckrows import row_colors
from digitalearth.web.builders.raster import (
    RASTER_OPACITY,
    draw_field,
    on_the_one_world,
)
from digitalearth.web.core.base import _require_layer_api, as_finite
from digitalearth.web.interaction.events import box_from_state, past_the_date_line

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = [
    "CloudInView",
    "InViewMixin",
    "RasterInView",
    "cloud_rows",
    "opened_store",
]

#: How much further than the screen a part is read at each side, as a share of its width, so that a small move shows no
#: edge.
_MARGIN = 0.25

#: How GDAL names a place on a server, by the scheme of its address.
_REMOTE = {
    "http": "/vsicurl/http://",
    "https": "/vsicurl/https://",
    "s3": "/vsis3/",
    "gs": "/vsigs/",
}


def _widened(bounds: Bounds) -> tuple[float, float, float, float]:
    """Return a view with a margin around it.

    Args:
        bounds: What the viewer sees, in degrees.

    Returns:
        West, south, east and north. The margin can go past 180 degrees east or west.
    """
    west, south, east, north = bounds.as_bbox()
    wide, high = _MARGIN * (east - west), _MARGIN * (north - south)
    return west - wide, max(south - high, -90.0), east + wide, min(north + high, 90.0)


def _box_in(crs: Any, box: tuple[float, ...]) -> tuple[float, ...]:
    """Return a box of degrees as the box around it in another CRS.

    Args:
        crs: The CRS.
        box: West, south, east and north.

    Returns:
        The lowest x and y, and the highest. Not a number when none of the box can be placed there.
    """
    from pyramids.base.crs import reproject_coordinates

    west, south, east, north = box
    west, east = max(west, -180.0), min(east, 180.0)
    # Points along the edges, because a straight edge in degrees is a curve elsewhere.
    along, up = np.linspace(west, east, 21), np.linspace(south, north, 21)
    lon = np.concatenate([along, along, np.full(21, west), np.full(21, east)])
    lat = np.concatenate([np.full(21, south), np.full(21, north), up, up])
    x, y = (
        np.asarray(part, dtype=float)
        for part in reproject_coordinates(
            lon.tolist(), lat.tolist(), from_crs=4326, to_crs=crs
        )
    )
    known = np.isfinite(x) & np.isfinite(y)
    if not known.any():
        return (float("nan"),) * 4
    x, y = x[known], y[known]
    return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def opened_store(address: str, variable: str | None) -> tuple[Any, str]:
    """Open one variable of a Zarr store.

    Args:
        address: A folder, or the address of one on a server (`http`, `https`, `s3` or `gs`).
        variable: The variable's name; `None` takes the only one there is.

    Returns:
        The variable as a pyramids `Dataset`, a band for each step of its further dimensions, and its name.

    Raises:
        FileNotFoundError: when a folder is not there.
        ValueError: when the store has no such variable, or several and none was named.

    Examples:
        - Twelve months of the temperature of the sea, on a grid of 2 degrees:
            ```python
            >>> from digitalearth.web.builders.inview import opened_store
            >>> sea, name = opened_store("examples/data/sea_surface_temperature.zarr", None)
            >>> name, sea.band_count, sea.rows, sea.columns
            ('sst', 12, 89, 180)

            ```
        - A variable it does not have is refused with those it has:
            ```python
            >>> from digitalearth.web.builders.inview import opened_store
            >>> opened_store("examples/data/sea_surface_temperature.zarr", "salt")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: WebMap.zarr(): no variable 'salt'; name one of [...'sst'...] with variable=, ...

            ```
    """
    from pyramids.dataset import Dataset

    scheme, _, rest = address.partition("://")
    if rest and scheme.lower() in _REMOTE:
        place = f"{_REMOTE[scheme.lower()]}{rest.rstrip('/')}"
    elif Path(address).exists():
        place = str(address)
    else:
        raise FileNotFoundError(f"WebMap.zarr(): there is no store at {address!r}")
    with warnings.catch_warnings():
        # It says that a store with several variables has no bands of its own, which is why one is opened below.
        warnings.simplefilter("ignore")
        store = Dataset.read_file(f'ZARR:"{place}"')
    held = {part.name.rpartition(":/")[2]: part.name for part in store.subdatasets}
    if not held and variable is None:
        # The one variable there is, which the reader does not name.
        return store, Path(place).stem
    # The edges of the cells are variables too, and not maps. A folder lists its files in no order on some systems.
    maps = sorted(name for name in held if not name.endswith(("_bnds", "_bounds")))
    if variable is None and len(maps) == 1:
        variable = maps[0]
    named = held.get(str(variable), f'ZARR:"{place}":/{variable}')
    if variable is not None:
        try:
            return Dataset.read_file(named), variable
        except (RuntimeError, OSError, ValueError):
            pass
    asked = "" if variable is None else f"no variable {variable!r}; "
    known = (
        f"name one of {maps} with variable="
        if maps
        else "it has one, which needs no name"
    )
    raise ValueError(f"WebMap.zarr(): {asked}{known}, from the store {address!r}")


@dataclass
class RasterInView:
    """A band of a raster, read no finer than a picture needs.

    Attributes:
        dataset: The raster, which reads parts of itself.
        band: The 1-based band.
        crs: The CRS of a raster that names none; `None` takes degrees where its cells can be some.
        cells: The most cells a picture has along its longer side.

    Examples:
        - A raster of 400 by 600 cells as at most 100, whole and for a view of one degree:
            ```python
            >>> import numpy as np
            >>> from pyramids.dataset import Dataset, GeoReference
            >>> from digitalearth.base.spec import Bounds
            >>> from digitalearth.web.builders.inview import RasterInView
            >>> grid = GeoReference(top_left_corner=(5, 53), cell_size=0.01, epsg=4326)
            >>> raster = Dataset.from_array(np.arange(240000.0).reshape(400, 600), geo_ref=grid)
            >>> view = RasterInView(raster, cells=100)
            >>> view.at(None).geotransform[1]
            0.06
            >>> round(view.at(Bounds(7, 51, 7.5, 51.5, crs=4326)).geotransform[1], 6)
            0.01

            ```
    """

    dataset: Any
    band: int = DEFAULT_BAND
    crs: Any = None
    cells: int = 1024
    _known: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Work out the CRS, and refuse a raster that cannot be cut into parts.

        Raises:
            ValueError: when the raster names no CRS, none was given, and its cells cannot be degrees; when it is turned
                against its axes, or does not say where it lies; and when it has no such band.
        """
        left, across, tilt, top, turn, down = self.dataset.geotransform
        if tilt or turn:
            raise ValueError(
                "WebMap.zarr() draws a grid that lies along its axes; this one is turned"
            )
        if (left, across, top, down) == (0, 1, 0, 1):
            # What the reader answers when it finds no even spacing, which would put any grid beside Africa.
            raise ValueError(
                "WebMap.zarr(): the store does not say where its cells are, or they are not evenly spaced"
            )
        if not 1 <= self.band <= self.dataset.band_count:
            raise ValueError(
                f"WebMap.zarr() has bands 1 to {self.dataset.band_count} to draw; got band={self.band!r}"
            )
        crs = declared_crs(self.dataset) or self.crs
        if crs is None:
            east = left + across * self.dataset.columns
            edges = (top, top + down * self.dataset.rows)
            if (
                min(left, east) < -360
                or max(left, east) > 540
                or max(map(abs, edges)) > 91
            ):
                raise ValueError(
                    "WebMap.zarr(): the store names no CRS, and its cells are not in degrees; name it with crs="
                )
            crs = 4326
        self._known = crs

    @property
    def _goes_round(self) -> bool:
        """Whether the grid goes once around the world, so that its last column lies beside its first."""
        _, across, *_ = self.dataset.geotransform
        whole = abs(across * self.dataset.columns)
        return bool(is_geographic(self._known)) and abs(whole - 360) < abs(across)

    @staticmethod
    def _span(
        start: float, step: float, count: int, low: float, high: float
    ) -> tuple[int, int]:
        """Return which cells along one axis lie between two places.

        Args:
            start: Where the first cell begins.
            step: The size of a cell, negative when the axis runs down.
            count: How many cells there are.
            low: The one place.
            high: The other.

        Returns:
            The number of the first cell, and one past the last. The same number twice when there are none.
        """
        first, last = sorted(((low - start) / step, (high - start) / step))
        begin = min(max(int(np.floor(first + 1e-6)), 0), count)
        return begin, max(begin, min(int(np.ceil(last - 1e-6)), count))

    def at(self, bounds: Bounds | None, screen: float | None = None) -> Any:
        """Read the part a view shows.

        Args:
            bounds: What the viewer sees, in degrees; `None` for the whole raster. A side can lie past 180 degrees, and
                a raster in another CRS than degrees is then read whole.
            screen: How many pixels wide the map is, to read no more cells than it shows.

        Returns:
            A pyramids `Dataset` of one band; `None` when the raster is not in view.
        """
        data = self.dataset
        _, across, _, top, _, down = data.geotransform
        first, last = self._columns(-180.0, 180.0) if self._goes_round else (0, None)
        begin, end = 0, data.rows
        if (
            bounds is not None
            and past_the_date_line(bounds)
            and not is_geographic(self._known)
        ):
            # In metres that is no box, so all of the raster is read.
            bounds = None
        if bounds is not None:
            box: tuple[float, ...] = _widened(bounds)
            if not is_geographic(self._known):
                box = _box_in(self._known, box)
            if not np.isfinite(box).all():
                return None
            west, south, east, north = box
            first, last = self._columns(west, east)
            begin, end = self._span(top, down, data.rows, south, north)
        last = data.columns if last is None else last
        if first >= last or begin >= end:
            return None
        most = self.cells
        if bounds is not None and screen:
            most = min(most, int(np.ceil(screen * (1 + 2 * _MARGIN))))
        step = max(1, int(np.ceil(max(last - first, end - begin) / max(most, 1))))
        high = int(np.ceil((end - begin) / step))
        parts = [
            self._read(from_, to, begin, end, step, high)
            for from_, to in self._runs(first, last)
        ]
        from pyramids.dataset import Dataset, GeoReference

        cells = np.concatenate(parts, axis=1)
        return Dataset.from_array(
            cells,
            geo_ref=GeoReference(
                geo=(
                    self._edge(first, last),
                    across * (last - first) / cells.shape[1],
                    0.0,
                    top + begin * down,
                    0.0,
                    down * (end - begin) / cells.shape[0],
                ),
                epsg=self._known,
            ),
            no_data_value=missing_value(data, self.band),
        )

    def _columns(self, west: float, east: float) -> tuple[int, int]:
        """Return the columns between two places, counted on past the raster's edge when it goes round the world.

        Args:
            west: The one place, in the raster's CRS.
            east: The other.

        Returns:
            The number of the first column, and one past the last. The same number twice when there are none.
        """
        left, across, *_ = self.dataset.geotransform
        count = self.dataset.columns
        if self._goes_round:
            first = int(np.floor((west - left) / across + 1e-6))
            last = int(np.ceil((east - left) / across - 1e-6))
            return first, min(last, first + count)
        # A grid of the Pacific counts from 140 to 260, and a viewer beyond the date line from -180.
        turns = (0.0, 360.0, -360.0) if is_geographic(self._known) else (0.0,)
        spans = [
            self._span(left, across, count, west + turn, east + turn) for turn in turns
        ]
        return max(spans, key=lambda span: span[1] - span[0])

    def _edge(self, first: int, last: int) -> float:
        """Return where a part begins, on the one world the map has a place for.

        Args:
            first: The part's first column.
            last: One past its last.

        Returns:
            The place of its western edge. In degrees, the middle of the part lies from -180 up to 180: the browser
            draws nothing of a picture whose middle lies past that.
        """
        left, across, *_ = self.dataset.geotransform
        west, east = left + first * across, left + last * across
        if is_geographic(self._known):
            west, _ = on_the_one_world(west, east)
        return float(west)

    def _runs(self, first: int, last: int) -> list[tuple[int, int]]:
        """Return the columns of a part as they are stored.

        Args:
            first: The first column, counted from the raster's first, and below 0 to the west of it.
            last: One past the last.

        Returns:
            One run of columns, or two when the part lies across the raster's edge.
        """
        count = self.dataset.columns
        runs, at = [], first
        while at < last:
            stored = at % count
            length = min(last - at, count - stored)
            runs.append((stored, stored + length))
            at += length
        return runs

    def _read(
        self, first: int, last: int, begin: int, end: int, step: int, high: int
    ) -> Any:
        """Read a block of cells, one of every few.

        Args:
            first: The first column.
            last: One past the last column.
            begin: The first row.
            end: One past the last row.
            step: How many cells one of the result stands for, each way.
            high: How many rows the result has.

        Returns:
            The values, `(high, columns)`.
        """
        left, across, _, top, _, down = self.dataset.geotransform
        # Just inside the cells: pyramids reads whole ones, and a box on an edge can be a rounding away from the next.
        inside = 1e-3
        x = (left + (first + inside) * across, left + (last - inside) * across)
        y = (top + (begin + inside) * down, top + (end - inside) * down)
        return self.dataset.cog.read_part(
            (min(x), min(y), max(x), max(y)),
            dst_width=int(np.ceil((last - first) / step)),
            dst_height=high,
            band=self.band - 1,
            resampling="nearest",
        )


#: The fields of a point cloud's file it can be coloured by, as the 3-D tier names them.
_CLOUD_FIELDS = ("classification", "intensity", "return_number", "x", "y", "z")


@dataclass
class CloudInView:
    """A file of points, read no denser than a screen needs.

    Attributes:
        address: A LAS, LAZ or COPC file, or an EPT folder; the last two also on a server.
        most: The most points a read returns.
        crs: The CRS of a file that names none.

    Examples:
        - A thousand points of a scan of 220,999, spread over all of it:
            ```python
            >>> from digitalearth.web.builders.inview import CloudInView
            >>> places, _ = CloudInView("examples/data/golden_beach_lidar.laz", most=1000).at(None)
            >>> places.shape
            (1000, 3)

            ```
        - As many again in a tenth of its width, where the viewer looks:
            ```python
            >>> from digitalearth.base.spec import Bounds
            >>> from digitalearth.web.builders.inview import CloudInView
            >>> scan = CloudInView("examples/data/golden_beach_lidar.laz", most=1000)
            >>> places, _ = scan.at(Bounds(-76.683, 38.494, -76.6827, 38.4942, crs=4326))
            >>> len(places), round(float(places[:, 0].max() - places[:, 0].min()), 4)
            (1000, 0.0004)

            ```
    """

    address: str
    most: int = 200_000
    crs: Any = None
    _brightest: int | None = field(default=None, repr=False, compare=False)

    @cached_property
    def _reader(self) -> tuple[Callable[..., Any], tuple[float, ...], int]:
        """How a part is read, what the file covers and how many points it has.

        Raises:
            ImportError: when `pointclouds` is not installed, or what it needs for a file on a server.
            FileNotFoundError: when the file is not there.
            ValueError: when it is not a point cloud.
        """
        try:
            from pointclouds import PointCloud
            from pointclouds.io import copc, ept
        except ImportError as error:
            raise ImportError(
                "WebMap.point_cloud() needs the optional dependency 'pointclouds' to read a file. "
                "Install it with:  pip install 'digitalearth[web]'"
            ) from error
        source: Any = self.address
        remote = "://" in self.address
        if (
            self.address.endswith("ept.json")
            or Path(self.address, "ept.json").is_file()
        ):
            header = ept.read_header(source)
        elif not self.address.lower().endswith(".copc.laz") and not remote:
            whole = PointCloud.read_file(source)
            covers = whole.bounds if whole.count else (0.0,) * 4
            return self._from_memory(whole), covers, whole.count
        else:
            if remote:
                source = self._on_a_server()
            header = copc.read_header(source)
        self.crs = header.crs or self.crs

        def read(box: Any, spacing: float | None, fields: Sequence[str]) -> Any:
            """Read a box from the file, down to the points a spacing needs."""
            return PointCloud.read_window(
                source, bbox=box, resolution=spacing, dimensions=tuple(fields)
            )

        return read, header.bounds, header.count

    def _from_memory(self, whole: Any) -> Callable[..., Any]:
        """Return how a part is read from a file without an index, which has to be read whole.

        Args:
            whole: The points of the file.

        Returns:
            A function of a box, a spacing and the fields, of which it needs the first.
        """
        self.crs = whole.crs or self.crs

        def read(box: Any, _spacing: float | None, _fields: Sequence[str]) -> Any:
            """Cut a box out of the points."""
            return whole if box is None else whole.clip(bbox=box)

        return read

    def _on_a_server(self) -> Any:
        """Open the file where it is, so that only the parts that are read are fetched.

        Returns:
            The open file.

        Raises:
            ImportError: when the library that does this is not installed.
        """
        try:
            import fsspec
        except ImportError as error:
            raise ImportError(
                "WebMap.point_cloud() needs pointclouds' optional cloud stack to read a file on a server. "
                "Install it with:  pip install 'pointclouds[cloud]'"
            ) from error
        return fsspec.open(self.address, "rb").open()

    @property
    def _plane(self) -> Any:
        """The CRS the points lie in on the map, without the one their heights are measured in.

        Raises:
            ValueError: when the file names none, and none was given.
        """
        if self.crs is None:
            raise ValueError(
                f"WebMap.point_cloud(): {self.address!r} names no CRS, so its points have no place on a map; name it "
                "with crs="
            )
        parts = getattr(self.crs, "sub_crs_list", None) or []
        return next((part for part in parts if not part.is_vertical), self.crs)

    def at(self, bounds: Bounds | None, fields: Sequence[str] = ()) -> Any:
        """Read the points a view shows.

        Args:
            bounds: What the viewer sees, in degrees; `None` for the whole file.
            fields: Further fields of the points to read.

        Returns:
            The places, `(points, 3)` in degrees and in the file's own heights, and the cloud they are from. `None` when
            no point is in view.
        """
        from pyramids.base.crs import reproject_coordinates

        read, (left, low, right, high), count = self._reader
        plane = self._plane
        box = None
        if bounds is not None:
            west, south, east, north = _box_in(plane, _widened(bounds))
            box = (max(west, left), max(south, low), min(east, right), min(north, high))
            if not (box[0] < box[2] and box[1] < box[3]):
                return None
        across, up = (
            (box or (left, low, right, high))[2:],
            (box or (left, low, right, high))[:2],
        )
        area = (across[0] - up[0]) * (across[1] - up[1])
        whole = max((right - left) * (high - low), 1e-12)
        # The spacing that gives as many points as are wanted, where the file has more than that.
        dense = count * area / whole > self.most
        spacing = float(np.sqrt(area / self.most)) if dense and area > 0 else None
        cloud = read(box, spacing, fields)
        if cloud.count > self.most:
            cloud = cloud.decimate(target=self.most, seed=0)
        if not cloud.count:
            return None
        lon, lat = reproject_coordinates(
            cloud.x.tolist(),
            cloud.y.tolist(),
            from_crs=plane,
            to_crs=4326,
            precision=None,
        )
        return np.column_stack([lon, lat, cloud.z]), cloud

    def values(self, cloud: Any, name: str) -> Any:
        """Return one field of some points.

        Args:
            cloud: The points, as :meth:`at` returned them.
            name: The field.

        Returns:
            A number for each point.

        Raises:
            ValueError: when a cloud has no such field.
        """
        held = np.asarray(getattr(cloud, name.lower()), dtype=float)
        if len(held) != cloud.count:
            raise ValueError(
                f"WebMap.point_cloud(): {self.address!r} has no {name!r} to colour by"
            )
        return held

    def colours(self, cloud: Any) -> Any:
        """Return the colours a scanner gave some points.

        Args:
            cloud: The points, read with the fields `red`, `green` and `blue`.

        Returns:
            Red, green and blue from 0 to 255, `(points, 3)`; `None` for a file without colours.
        """
        parts = [np.asarray(getattr(cloud, name)) for name in ("red", "green", "blue")]
        if any(len(part) != cloud.count for part in parts):
            return None
        held = np.column_stack(parts)
        if self._brightest is None:
            # Two bytes for each colour in most files, and one in some. The first read is of the whole file.
            self._brightest = 65535 if held.max() > 255 else 255
        return np.round(held / self._brightest * 255).clip(0, 255).astype(np.uint8)


def cloud_rows(
    cloud: CloudInView, props: Mapping[str, Any], bounds: Bounds | None
) -> dict[str, Any] | None:
    """Return the points a view shows, as a page takes them.

    Args:
        cloud: The file.
        props: What the layer's description says about their colour.
        bounds: What the viewer sees, or `None` for the whole file.

    Returns:
        The table, as :mod:`~digitalearth.web.builders.columns` writes one; `None` when no point is in view.
    """
    name, fill = props.get("value_column"), props.get("fill")
    found = cloud.at(bounds, [name] if name else ["red", "green", "blue"])
    if found is None:
        return None
    places, held = found
    columns = {"position": packed_array(places)}
    if fill is not None:
        painted = np.array(row_colors(fill, cloud.values(held, str(name))))
        columns["color"] = packed_array(painted.astype(np.uint8))
    elif (scanned := cloud.colours(held)) is not None:
        columns["color"] = packed_array(scanned)
    return {"columns": columns}


class InViewMixin(_MixinBase):
    """Capability mixin for files that are read by the part a viewer looks at."""

    if TYPE_CHECKING:  # what the sibling mixins of the composed map provide
        _band_key: Callable[..., dict]

    def zarr(
        self,
        store: str | PathLike[str],
        variable: str | None = None,
        *,
        band: int = DEFAULT_BAND,
        limits: tuple[float, float] | None = None,
        cmap: str | None = None,
        units: str | None = None,
        crs: Any = None,
        opacity: Maybe[float] = UNSET,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Draw a variable of a Zarr store, in more detail as the viewer zooms in.

        The page gets a coarse copy, of at most 1,024 cells along the longer side. In a notebook Python reads the part
        in view again each time the map comes to rest, as finely as the screen shows it. A saved page has no Python
        behind it and keeps the coarse copy; :meth:`field` with a `tiles=` route writes all of the detail beside a page.

        Args:
            store: The store's folder, or its address on a server (`https`, `s3` or `gs`).
            variable: The variable; `None` takes the only one the store has.
            band: The 1-based step of a variable with a time or a depth. Several further dimensions count as one, the
                last of them fastest.
            limits: The two values the colours span. `None` takes the lowest and the highest of the coarse copy, which
                may miss a single cell.
            cmap: The matplotlib colormap; `None` takes the one that suits the variable.
            units: What the values are measured in, for the key.
            crs: The CRS of a store that names none. `None` takes degrees where its cells can be some.
            opacity: Opacity in `[0, 1]`; left out, the one every raster has.
            name: The layer's id; `None` numbers it `raster-1`, `raster-2`, …
            visible: Whether the layer starts drawn.

        Returns:
            This map (chainable).

        Raises:
            FileNotFoundError: when there is no such folder.
            ValueError: when the store has no such variable, or several and none was named; when it has no such band;
                when its cells are not evenly spaced, or its CRS is not known; when `opacity` is not a finite number;
                when `limits` is not two finite numbers; and when the band has no value to draw.

        Examples:
            - The temperature of the sea in July 2021, the seventh month of a store of twelve:
                ```python
                >>> from digitalearth.web import WebMap
                >>> store = "examples/data/sea_surface_temperature.zarr"
                >>> m = WebMap().zarr(store, "sst", band=7, name="july").legend()
                >>> m.get_layer("july").symbology.encoding("color").field
                'sst'

                ```
            - Its colours over a range of one's own, which leaves the colours of two months comparable:
                ```python
                >>> from digitalearth.web import WebMap
                >>> store = "examples/data/sea_surface_temperature.zarr"
                >>> m = WebMap().zarr(store, "sst", band=1, limits=(0, 30))
                >>> m.last_legend["values"]
                [0.0, 7.5, 15.0, 22.5, 30.0]

                ```
            - A range that is not two values is refused by name, and nothing is drawn:
                ```python
                >>> from digitalearth.web import WebMap
                >>> store = "examples/data/sea_surface_temperature.zarr"
                >>> m = WebMap()
                >>> m.zarr(store, "sst", band=1, limits=(0,))
                Traceback (most recent call last):
                    ...
                ValueError: WebMap.zarr() needs limits= as two finite numbers, the low and the high; got (0,)
                >>> m.layer_ids
                []

                ```

        See Also:
            digitalearth.web.builders.raster.RasterMixin.cog: a raster file the page reads by itself.
        """
        call = "WebMap.zarr()"
        _require_layer_api()
        ask = Ask()
        shown = as_finite(ask("opacity", opacity, RASTER_OPACITY), "opacity", call)
        held = {
            "address": fspath(store),
            "variable": variable,
            "band": int(band),
            "crs": None if crs is None else str(crs),
        }
        view, title = self._raster_in_view(held)
        coarse = view.at(None)
        source = self._display_source_or_skip(coarse, band=1, layer="zarr")
        if source is None:
            return self
        styling = get_source(np.zeros((1, 1)), metadata={"variable": title})
        ramp = self._auto_cmap(styling, cmap)
        self.last_units = self._auto_units(styling, units)
        if limits is None:
            values = read_masked_band(coarse)
            if not np.isfinite(values).any():
                raise ValueError(
                    f"{call}: band {band} of {title!r} has no value to draw"
                )
            limits = float(np.nanmin(values)), float(np.nanmax(values))
        else:
            limits = self._two_limits(limits, call)
        scale = Scale.from_limits(*(as_finite(edge, "limits", call) for edge in limits))
        self.last_legend = self._band_key(title, scale, ramp, None)
        self.last_breaks = list(self.last_legend["values"])
        if self.last_units:
            self.last_legend["units"] = self.last_units
        layer_id = self._layer_id("raster", name)
        if self._index_layer(
            layer_id,
            name,
            kind="raster",
            visible=visible,
            placed=coarse,
            symbology=Symbology(
                encodings={"color": Encoding.by_field("color", title, scale=scale)},
                props={
                    **ask.record,
                    "store": held,
                    "cmap": ramp,
                    "vmin": None,
                    "vmax": None,
                    "opacity": shown,
                    "band": DEFAULT_BAND,
                },
            ),
        ):
            self._last_layer_id = layer_id
        return self

    @staticmethod
    def _two_limits(limits: Any, call: str) -> tuple[Any, Any]:
        """Return the two values a caller's `limits=` holds, or refuse what is not two values.

        The values were unpacked straight into `Scale.from_limits`, so one value or three raised Python's
        message about that function's arguments, a single number raised `'float' object is not iterable`, and
        `b"ab"` was read as the numbers 97 and 98.

        Args:
            limits: The caller's `limits=`.
            call: The public method, for the message.

        Returns:
            The low and the high value, as they were given. Whether each is a finite number is the caller's
            next check.

        Raises:
            ValueError: when `limits` is text, or does not hold exactly two values.

        Examples:
            - Two values come back as they were given, whatever holds them. Text that reads as a number is
              left as text for the caller's check of each end:
                ```python
                >>> from digitalearth.web.builders.inview import InViewMixin
                >>> InViewMixin._two_limits([0, 30], "WebMap.zarr()")
                (0, 30)
                >>> InViewMixin._two_limits(("1", "900"), "WebMap.zarr()")
                ('1', '900')

                ```
            - Three values are one too many, and the refusal names the method it was called for:
                ```python
                >>> from digitalearth.web.builders.inview import InViewMixin
                >>> InViewMixin._two_limits((0, 15, 30), "WebMap.zarr()")
                Traceback (most recent call last):
                    ...
                ValueError: WebMap.zarr() needs limits= as two finite numbers, the low and the high; got (0, 15, 30)

                ```
            - Two characters of text are not two values, though they could be read as the numbers 97 and 98:
                ```python
                >>> from digitalearth.web.builders.inview import InViewMixin
                >>> InViewMixin._two_limits(b"ab", "WebMap.zarr()")
                Traceback (most recent call last):
                    ...
                ValueError: WebMap.zarr() needs limits= as two finite numbers, the low and the high; got b'ab'

                ```

        See Also:
            zarr: the builder whose `limits=` this reads.
        """
        try:
            edges = () if isinstance(limits, (str, bytes)) else tuple(limits)
        except TypeError:
            edges = ()
        if len(edges) != 2:
            raise ValueError(
                f"{call} needs limits= as two finite numbers, the low and the high; got {limits!r}"
            )
        return edges[0], edges[1]

    def _raster_in_view(self, held: Mapping[str, Any]) -> tuple[RasterInView, str]:
        """Return the open store a layer is drawn from.

        Args:
            held: Its `address`, `variable`, `band` and `crs`, as the layer's description has them.

        Returns:
            The band, and the name of its variable.
        """
        key = (
            "store",
            *(held[part] for part in ("address", "variable", "band", "crs")),
        )
        if key not in self._in_view:
            data, title = opened_store(held["address"], held["variable"])
            self._in_view[key] = (
                RasterInView(data, held["band"], held["crs"]),
                title,
            )
        opened: tuple[RasterInView, str] = self._in_view[key]
        return opened

    def _cloud_in_view(self, held: Mapping[str, Any]) -> CloudInView:
        """Return the open file a cloud is drawn from.

        Args:
            held: Its `address`, `most` and `crs`, as the layer's description has them.

        Returns:
            The file.
        """
        key = ("file", *(held[part] for part in ("address", "most", "crs")))
        if key not in self._in_view:
            self._in_view[key] = CloudInView(**held)
        opened: CloudInView = self._in_view[key]
        return opened

    def _file_values(self, held: Mapping[str, Any], name: str | None) -> Any:
        """Return what the points of a file are coloured by, over the whole file.

        Reads the file even when nothing is asked for, so that one that cannot be drawn is refused by the builder.

        Args:
            held: The file, as the layer's description has it.
            name: The field, or `None`.

        Returns:
            The values as a column; `None` when no field was named.
        """
        import pandas as pd

        if name is not None and name.lower() not in _CLOUD_FIELDS:
            raise ValueError(
                f"WebMap.point_cloud() cannot colour a file by {name!r}; choose one of {list(_CLOUD_FIELDS)}"
            )
        cloud = self._cloud_in_view(held)
        found = cloud.at(None, [name] if name else ["red", "green", "blue"])
        if found is None:
            raise ValueError(
                f"WebMap.point_cloud(): {held['address']!r} holds no points"
            )
        self._note_lonlat_bounds(
            (*found[0][:, :2].min(axis=0), *found[0][:, :2].max(axis=0))
        )
        return None if name is None else pd.Series(cloud.values(found[1], name))

    def _show_detail(self, view: Viewport) -> None:
        """Send the parts in view of the layers that are read by view.

        Args:
            view: What the viewer sees.
        """
        if self._widget is None:
            return
        screen = None
        # The view has no bounds while the date line is on the screen, and a grid can go on past it.
        box = box_from_state(self._widget.view_state)
        if box is not None and view.zoom is not None:
            west, _, east, _ = box.as_bbox()
            screen = 512 * 2.0**view.zoom * (east - west) / 360
        for layer_id in self.layer_ids:
            layer = self.get_layer(layer_id)
            props = layer.symbology.props
            if not layer.visible:
                continue
            if props.get("store") is not None:
                self._show_part(layer, box, screen)
            elif props.get("file") is not None:
                rows = cloud_rows(
                    self._cloud_in_view(props["file"]), props, view.bounds
                )
                if rows is not None:
                    self._widget.add_call("showTable", layer_id, rows)

    def _show_part(
        self, layer: LayerSpec, bounds: Bounds | None, screen: float | None
    ) -> None:
        """Send the part of a raster that is in view.

        The part is drawn by the drawer of a whole raster, which notes where its picture stands. The map keeps
        two records of that, and both are put back once the part is drawn: the extent the map frames on, and
        what has been noted and is not yet filed under a layer. Left as the drawer set them, the map would open
        on the part this viewer looked at, and the next layer added would be filed with that part as well as
        its own data, so that the map still framed the part once the store was removed.

        Nothing is sent when the store has no cell in view, or none with a value.

        Args:
            layer: The layer's description, whose `store` says which variable and band to read.
            bounds: What the viewer sees, in degrees; `None` for the whole store.
            screen: How many pixels wide the map is, to read no more cells than it shows; `None` reads up to as
                many cells as the coarse copy may hold.

        Examples:
            - A look at the North Atlantic sends one picture of that part, and the map still frames the whole
              store:
                ```python
                >>> from digitalearth.base.spec import Bounds
                >>> from digitalearth.web import WebMap
                >>> store = "examples/data/sea_surface_temperature.zarr"
                >>> m = WebMap().zarr(store, "sst", band=1, name="sea")
                >>> widget = m.render()
                >>> m._show_part(m.get_layer("sea"), Bounds(-40, 30, -30, 40, crs=4326), 512.0)
                >>> name, (source, _, corners) = widget.to_dict()["calls"][-1]
                >>> name, source, corners[0], corners[2]
                ('showImage', 'sea-src', [-43.0, 43.0], [-27.0, 27.0])
                >>> m._data_bounds
                [-181.0, -89.0, 179.0, 89.0]

                ```
            - Nothing is left noted after the look, so a layer added next is filed with its own extent only:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.base.spec import Bounds
                >>> from digitalearth.web import WebMap
                >>> store = "examples/data/sea_surface_temperature.zarr"
                >>> m = WebMap().zarr(store, "sst", band=1, name="sea")
                >>> widget = m.render()
                >>> m._show_part(m.get_layer("sea"), Bounds(-40, 30, -30, 40, crs=4326), 512.0)
                >>> ports = gpd.GeoDataFrame(geometry=[Point(0.0, 0.0), Point(1.0, 1.0)], crs=4326)
                >>> m.points(ports, name="ports").remove_layer("sea")._data_bounds
                [0.0, 0.0, 1.0, 1.0]

                ```

        See Also:
            _show_detail: calls this for every visible layer that is read by view, each time the map comes to rest.
        """
        view, _ = self._raster_in_view(layer.symbology.props["store"])
        part = view.at(bounds, screen)
        # A part of the sea, for a variable of the land, has nothing to colour.
        if part is None or not np.isfinite(read_masked_band(part)).any():
            return
        opened, noted = self._data_bounds, self._noted_extent
        source = draw_field(self, part, layer).source_spec
        # The map opens on all of the store the next time, wherever this viewer looked.
        self._data_bounds, self._noted_extent = opened, noted
        self._widget.add_call(
            "showImage", f"{layer.id}-src", source["url"], source["coordinates"]
        )
