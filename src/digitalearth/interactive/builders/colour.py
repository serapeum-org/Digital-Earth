"""How one column becomes colour: a ramp, classes, or one colour per value.

`points`, `lines`, `polygons` and `choropleth` all colour by a column, and a dashboard colours the same layer again by
another one. They ask here, with a :class:`ColourRequest`, and get one :class:`ColourPlan` back, so a layer looks the
same whichever of them drew it.
"""

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from digitalearth.base.raster_classes import is_categorical
from digitalearth.base.spec import DataRef, Encoding, Scale, Symbology
from digitalearth.base.symbology import sample_cmap
from digitalearth.interactive.render.style_fold import limits_scale

__all__ = ["ColourPlan", "ColourRequest"]


def _classifiable(features: Any) -> Any:
    """Return the frame a column is classified from, opening a path the way the drawer opens one.

    Every builder on this tier takes a path as well as an opened object, and a path is the only input a
    figure can be *written* with: `DataRef.of` records a path as a path and anything else as an `object:`
    reference, which `FigureSpec.to_dict` refuses. The unclassified branches never had to read the data
    themselves — they hand the caller's argument to `add_layer` and the renderer opens it at draw time —
    but classifying is different: the class edges or the distinct values have to be known before the layer
    is described, because they are part of the description. Indexing the argument itself answered
    `TypeError: string indices must be integers` for the one input that yields a storable figure
    (review M8).

    Opened through the same reference the layer is registered under, so a path is read by exactly the
    resolver that will read it again at draw time. Only the classification reads this frame; the caller's
    own argument stays the layer's source, so the figure still records the path rather than an object.

    Args:
        features: The caller's argument — a `FeatureCollection`, a GeoDataFrame, or a path or URL to one.

    Returns:
        A frame whose columns can be read. An object is handed back untouched, so the common case opens
        nothing.
    """
    if isinstance(features, (str, os.PathLike)):
        return DataRef.of(features).open()
    return features


def _as_labels(gdf: Any, column: str, missing: str) -> Any:
    """Return a copy of `gdf` with one column read as discrete labels.

    Bokeh colours a numeric column by interpolating the palette; a categorical layer wants one colour per
    value, which it gets by the column arriving as strings. Missing rows take a label of their own so the
    palette can give them the neutral colour rather than a category's.

    Args:
        gdf: The frame to relabel.
        column: The column drawn as categories.
        missing: The label missing rows take.

    Returns:
        A copy of the frame with `column` as strings.
    """
    gdf = gdf.copy()
    absent = gdf[column].isna()
    gdf[column] = gdf[column].astype(str).mask(absent, missing)
    return gdf


def with_decimal_colours(gdf: Any, styling: Mapping[str, Any]) -> Any:
    """Return a frame whose whole-number colour columns are decimals.

    The engine takes a whole number that is the same in every row for a colour of its own: `1` is `#000001` and
    see-through, so the layer disappears. A decimal is always put through the colormap.

    Args:
        gdf: The rows a layer draws.
        styling: The layer's style, whose `color`, `fill_color` or `line_color` may name a column.

    Returns:
        A copy with those columns as decimals, or `gdf` itself when there are none.
    """
    named = {
        value
        for option, value in styling.items()
        if option.endswith("color") and isinstance(value, str) and value in gdf.columns
    }
    whole = [name for name in named if gdf[name].dtype.kind in "iu"]
    return gdf.astype(dict.fromkeys(whole, "float64")) if whole else gdf


def whole_range(gdf: Any, styling: Mapping[str, Any]) -> dict[str, Any]:
    """Return the limits that keep a feature's colour the same when only some of a layer's rows are drawn.

    Args:
        gdf: Every row of the layer.
        styling: Its style.

    Returns:
        The colour limits measured over all rows, or nothing when the colours do not depend on which are drawn:
        they are flat, one per value, cut into classes, or between limits of the caller's own.
    """
    column = styling.get("color")
    if (
        not isinstance(column, str)
        or column not in gdf.columns
        or gdf[column].dtype.kind not in "iuf"
        or {"clim", "color_levels"} & set(styling)
    ):
        return {}
    low, high = float(gdf[column].min()), float(gdf[column].max())
    return {"clim": (low, high)} if low < high else {}


def _categorical_scale(styling: dict, categories: list, labels: dict) -> Scale:
    """Return the categorical :class:`~digitalearth.base.spec.scale.Scale` a distinct-value fill was drawn with.

    Built from the very options the element is styled with rather than from a second pass over the column, so
    a swatch cannot disagree with the polygon beside it — which is the guarantee
    :mod:`digitalearth.base.spec.legend` exists for and the one ``last_breaks`` could only maintain by hand.

    The categories are the **string** form of the caller's values, because that is what this tier colours by:
    :func:`_categorical_style` relabels the column to `str(value)` and hands HoloViews a
    ``{label: colour}`` map, so the strings are the categories the picture actually has. It is also what lets
    the scale be written into a figure at all — a value with no JSON form (a timestamp, a tuple) would make
    `Symbology.to_dict` refuse a layer that draws perfectly well. ``last_breaks`` keeps the caller's own
    values, which is the one thing it still says that the scale does not.

    Args:
        styling: What :func:`_categorical_style` returned as the element's options; its ``cmap``
            is the ``{label: colour}`` map.
        categories: The caller's distinct values, in classifier order.
        labels: The relabelling that method returned, whose ``missing`` is the sentinel label the neutral
            fallback colour is filed under.

    Returns:
        The scale, one colour per category, carrying the missing colour when the column had gaps.
    """
    palette = dict(styling["cmap"])
    return Scale.categorical(
        [str(category) for category in categories],
        [palette[str(category)] for category in categories],
        missing=palette.get(labels["missing"]),
    )


def _graduated_scale(classified: dict, scheme: Any) -> Scale:
    """Return the classified :class:`~digitalearth.base.spec.scale.Scale` a graduated fill was drawn with.

    The same derivation as :func:`_categorical_scale`, for the other classified shape: the class edges the
    element's ``color_levels`` carry *are* the scale's breaks, so the key and the fill cut at one set of
    numbers rather than two that agree while nobody edits either.

    Args:
        classified: What :func:`_graduated_style` returned, whose ``color_levels`` are the edges.
        scheme: The scheme the caller asked for — a name, or an explicit sequence of edges. Taken as an
            argument because the options dict does not carry it and the call site does.

    Returns:
        The scale: the edges' own ends as the domain, the scheme, and the edges as its breaks.
    """
    edges = [float(edge) for edge in classified["color_levels"]]
    # Through `from_limits`, so the one degenerate case a classifier can still hand over — every edge equal —
    # is widened by the shared rule rather than raising out of a builder that has already styled its element.
    domain = Scale.from_limits(edges[0], edges[-1])
    return Scale(domain.vmin, domain.vmax, scheme=scheme, breaks=tuple(edges))


def _categorical_style(gdf: Any, column: str, *, cmap: str) -> tuple:
    """Relabel ``column`` as discrete strings and return the options that colour one per value.

    The one distinct-value colouring path in this tier, shared by `points` and
    `choropleth`, so an unordered column keys a point layer and a polygon layer
    identically. Splitting it out is what let ``points(scheme="categorical")`` work at all: it used to
    fall through to :func:`_graduated_style`, whose classifier coerces the column to ``float`` and so
    died with "could not convert string to float" on the very columns categorical colouring is for
    (review M3).

    Args:
        gdf: The frame carrying ``column`` — the caller's own, unwarped: a column's values are the same
            in any CRS, so the drawer's warp is the only one the layer needs (never mutated — a copy is
            relabelled and returned). A path or URL is opened first, by :func:`_classifiable`, because
            a path is the only input a figure can be written with (review M8).
        column: The attribute to colour by (any hashable value; assumed single-dtype: two
            values with the same text share a colour).
        cmap: A qualitative colormap name, already resolved by the caller's default.

    Returns:
        tuple: ``(options, categories, labels)`` — the ``color``/``cmap``/``colorbar`` options for the
        element, the original values in classifier order (what ``last_breaks`` records), and the
        relabelling the drawer applies: the column to read as discrete strings and the sentinel label
        missing rows take, as :func:`_as_labels` reads them.
    """
    from digitalearth.base.symbology import (
        MISSING_COLOR,
        categorical_colors,
        resolve_categorical_cmap,
    )

    gdf = _classifiable(gdf)
    categories, colors = categorical_colors(gdf[column], resolve_categorical_cmap(cmap))
    cmap_by_label = {
        str(category): color for category, color in zip(categories, colors)
    }
    # The column is drawn as discrete labels, each mapped to its own colour, so Bokeh colours it
    # categorically (a numeric column would map continuously and interpolate the palette). The
    # relabelling itself belongs to the drawer — :func:`_as_labels` — because a frame built here would
    # not survive into the description the layer is rebuilt from.
    missing = gdf[column].isna()
    # A sentinel label for missing rows that is guaranteed not to collide with a real category (which
    # could itself stringify to "n/a"/"nan"), so a genuine category is never overwritten by the fallback.
    missing_label = "n/a"
    while missing_label in cmap_by_label:
        missing_label += "_"
    if missing.any():
        # Missing values get an explicit neutral fallback, shared with the web and static tiers.
        cmap_by_label[missing_label] = MISSING_COLOR
    styling = {"color": column, "cmap": cmap_by_label, "colorbar": False}
    return styling, list(categories), {"column": column, "missing": missing_label}


def _graduated_style(gdf: Any, column: str, *, scheme: Any, k: int, cmap: str) -> dict:
    """Classify ``column`` and return the HoloViews options that draw it as flat classes.

    The one classification path in this tier, shared by `points` and `choropleth`, so a
    classified point layer and a classified polygon layer cannot land on different class edges. It is a
    thin adapter over :meth:`~digitalearth.base.spec.scale.Scale.breaks_of` — the **same** class edges
    the web and static tiers cut, through the one classifier seam — whose edges become HoloViews
    ``color_levels`` alongside a per-class ``cmap`` list, which is what makes Bokeh draw flat classes
    instead of interpolating the ramp.

    Args:
        gdf: The frame carrying ``column`` — the caller's own, unwarped: a column's values are the same
            in any CRS, so the drawer's warp is the only one the layer needs. A path or URL is opened
            first, by :func:`_classifiable`, because a path is the only input a figure can be written
            with (review M8).
        column: The numeric attribute to classify and colour by.
        scheme: A named scheme or an explicit sequence of class edges.
        k: Number of classes for a named scheme.
        cmap: Colormap sampled once per class, or an explicit sequence of colours — which is taken as
            given, so it must carry exactly one colour per class. A shorter list is **refused**, not
            recycled: the renderer clamps the extra classes onto the last colour it was given, so they
            would render identically and the classification would silently lose classes (review M5).

    Returns:
        dict: the ``color`` / ``cmap`` / ``color_levels`` / ``colorbar`` options for the element.

    Raises:
        ValueError: when the column cannot be classified (unknown scheme, no spread, ``k < 1``, …),
            wrapped with the column/scheme/``k`` context exactly as the web tier's ``_color_expr`` does;
            and when an explicit ``cmap`` sequence carries a different number of colours than the
            scheme produced classes — see the note above.
    """
    gdf = _classifiable(gdf)
    try:
        edges = Scale.breaks_of(gdf[column].to_numpy(), scheme, k)
    except ValueError as err:  # constant column, unknown scheme, k < 1, …
        # Scale's own message already names the scheme and `k`; this adds the one fact it cannot
        # know, the column. Repeating scheme/k here printed both twice in a row.
        raise ValueError(f"cannot classify column {column!r}: {err}") from err
    n_classes = len(edges) - 1
    colours = sample_cmap(cmap, n_classes)
    if len(colours) != n_classes:
        # A colormap *name* is sampled to fit; an explicit sequence is taken as given, so a short one
        # leaves classes sharing the last colour and a long one leaves colours unused — either way the
        # picture no longer shows the classification it claims (review M5).
        raise ValueError(
            f"cannot classify column {column!r}: cmap has "
            f"{len(colours)} colours for {n_classes} classes; pass one colour per class, or a "
            "colormap name to sample"
        )
    return {
        "color": column,
        "cmap": colours,
        "color_levels": [float(edge) for edge in edges],
        "colorbar": True,
    }


@dataclass(frozen=True)
class ColourPlan:
    """What colouring by a column comes to.

    Attributes:
        styling: The HoloViews options: the column, the colours, the class edges, the colour bar.
        encoding: What the layer's colour varies with, which a legend or colour bar hangs on. `None` for a layer in
            one flat colour, where a key would have nothing to explain.
        labels: For one colour per value, the relabelling the drawer applies to the column.
        breaks: The class edges, or the values that have a colour each. `None` for a ramp or a flat colour.
    """

    styling: Mapping[str, Any] = field(default_factory=dict)
    encoding: Encoding | None = None
    labels: Mapping[str, Any] | None = None
    breaks: list[Any] | None = None


def _listed(value: Any) -> Any:
    """Return a tuple as the list HoloViews and the classifier take, and anything else as it is."""
    return list(value) if isinstance(value, tuple) else value


@dataclass(frozen=True)
class ColourRequest:
    """What a caller asked a layer to be coloured by.

    Attributes:
        column: The column, or `None` for one flat colour.
        scheme: `None` for a ramp, `"categorical"` for a colour per value, a scheme's name, or the class edges.
        k: How many classes a named scheme cuts.
        cmap: The colormap, or a list of colours.
        clim: The two values a ramp runs between; `None` measures them.
    """

    column: str | None
    scheme: Any = None
    k: int = 5
    cmap: Any = "viridis"
    clim: Any = None

    def __post_init__(self) -> None:
        """Keep lists as tuples, so a request can be the value of a widget and part of a cache key."""
        for name in ("scheme", "cmap", "clim"):
            value = getattr(self, name)
            if isinstance(value, list):
                object.__setattr__(self, name, tuple(value))

    @property
    def is_categorical(self) -> bool:
        """Whether each value has a colour of its own."""
        return is_categorical(self.scheme)

    def plan(self, features: Any) -> ColourPlan:
        """Work out the colours.

        Args:
            features: The table, or a path to one. A ramp does not read it.

        Returns:
            The plan.

        Raises:
            ValueError: when the column cannot be cut into classes.
        """
        if not self.column:
            return ColourPlan()
        if self.is_categorical:
            styling, values, labels = _categorical_style(
                features, self.column, cmap=_listed(self.cmap)
            )
            scale = _categorical_scale(styling, values, labels)
            return ColourPlan(styling, self._bound_to(scale), labels, values)
        if self.scheme is not None:
            styling = _graduated_style(
                features,
                self.column,
                scheme=_listed(self.scheme),
                k=self.k,
                cmap=_listed(self.cmap),
            )
            scale = _graduated_scale(styling, self.scheme)
            return ColourPlan(
                styling, self._bound_to(scale), None, list(styling["color_levels"])
            )
        styling = {"color": self.column, "cmap": _listed(self.cmap), "colorbar": True}
        return ColourPlan(styling, self._bound_to(limits_scale(self.clim)))

    def for_column(self, column: str) -> "ColourRequest":
        """Return the same request for another column."""
        return ColourRequest(column, self.scheme, self.k, self.cmap, self.clim)

    def on_limits(self, limits: tuple[float, ...]) -> "ColourRequest":
        """Return the request with a ramp between two given values."""
        return ColourRequest(self.column, self.scheme, self.k, self.cmap, limits)

    def cut_at(self, edges: tuple[float, ...]) -> "ColourRequest":
        """Return the request with classes at given edges."""
        return ColourRequest(self.column, edges, self.k, self.cmap, self.clim)

    def _bound_to(self, scale: Scale | None) -> Encoding:
        """Return the colour channel, driven by the column through `scale`."""
        return Encoding.by_field("color", str(self.column), scale=scale)

    @classmethod
    def of(cls, symbology: Symbology) -> "ColourRequest":
        """Return what a drawn layer was asked for, read back off its description.

        Args:
            symbology: The layer's description.

        Returns:
            The request. Its column is `None` when the layer is in one flat colour.
        """
        encoding = symbology.encodings.get("color")
        if encoding is None or encoding.field is None:
            return cls(None)
        styling = {
            **dict(symbology.props.get("common") or {}),
            **dict(symbology.props.get("opts") or {}),
        }
        scale = encoding.scale
        asked = symbology.props.get("palette")
        if scale is not None and scale.is_categorical:
            # The colours drawn belong to this column's values; the palette they came from serves any.
            return cls(encoding.field, "categorical", cmap=asked or "viridis")
        # A classified layer is styled with one colour a class, and another column may have fewer classes.
        cmap = asked or symbology.props.get("cmap") or styling.get("cmap", "viridis")
        if isinstance(cmap, Sequence) and not isinstance(cmap, str):
            cmap = list(cmap)
        if scale is not None and scale.breaks:
            scheme = scale.scheme if isinstance(scale.scheme, str) else None
            return cls(
                encoding.field,
                scheme or list(scale.breaks),
                len(scale.breaks) - 1,
                cmap,
            )
        return cls(encoding.field, cmap=cmap, clim=styling.get("clim"))
