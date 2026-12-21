"""Where pyramids keeps each ``Dataset`` capability.

pyramids-core 0.90 removed the deprecated flat shortcuts on ``Dataset`` and left the engine accessors as the
only surface: ``ds.to_crs`` became ``ds.spatial.to_crs``, ``ds.read_array`` became ``ds.io.read_array``, and
``ds.read_part``/``ds.preview`` became ``ds.cog.read_part``/``ds.cog.preview``. Some names (``epsg``,
``no_data_value``) never moved.

That break is quiet, which is why this module exists. Code that asked ``hasattr(ds, "to_crs")`` to *detect*
the capability kept importing and kept running -- it simply stopped detecting it, so the reprojection was
skipped and the raster reached the renderer unwarped, in the wrong coordinates, with no error. The same gate
on ``read_part`` turned a windowed read into a full decode.

Keeping the mapping here means a capability gate and the call it guards cannot drift apart: every raster gate
asks ``supports()``, so none of them can go on testing a name that has moved. It does **not** centralise the
calls themselves -- ``engine_holder`` dispatches in one place (``base/crs.py``), while the reads and warps name
their accessor directly (``base/arrays.py``, ``base/sources/extractors.py``, ``base/sources/view.py``,
``interactive/app/interaction.py``, ``static/globe/textured_globe.py``, ``three_d/decoration/decoration.py``,
``web/builders/threed.py``), so a future move still edits those too.

It is engine-neutral: no renderer and no GIS engine is imported.
"""

from typing import Any

__all__ = ["ENGINE_OF", "engine_holder", "supports"]

#: Method name -> the ``Dataset`` engine accessor that carries it in pyramids >=0.90. A name absent here is
#: one that never moved off the flat surface, so it is looked for on the object itself.
ENGINE_OF: dict[str, str] = {
    "to_crs": "spatial",
    "read_array": "io",
    "read_part": "cog",
    "preview": "cog",
    "to_terrain_rgb": "io",
}


def engine_holder(data: Any, method: str) -> Any | None:
    """Return whichever object exposes `method` for `data`, or `None` if nothing does.

    Checks the engine accessor first. `NetCDF`, `Variable` and `DatasetCollection` keep a live flat `to_crs`
    *beside* their accessor, and preferring the accessor is what this package did before the 0.90 move, so the
    receiver stays the same for them. Anything carrying only the flat name -- a `GeoDataFrame`, a
    `FeatureCollection` -- has no accessor to find and is returned unchanged.

    Args:
        data: The object to resolve the method on. Any type; duck-typed throughout.
        method: The method name to look for, e.g. `"to_crs"`.

    Returns:
        The object to call `method` on, or `None` when neither the object nor its engine accessor has it.

    Examples:
        - An object carrying the method flat is handed back as-is:
            ```python
            >>> from digitalearth.base.engines import engine_holder
            >>> class Flat:
            ...     def to_crs(self, crs):
            ...         return crs
            >>> flat = Flat()
            >>> engine_holder(flat, "to_crs") is flat
            True

            ```
        - A pyramids >=0.90 shape resolves to the engine accessor that holds it:
            ```python
            >>> from digitalearth.base.engines import engine_holder
            >>> class Spatial:
            ...     def to_crs(self, crs):
            ...         return crs
            >>> class Dataset:
            ...     spatial = Spatial()
            >>> engine_holder(Dataset(), "to_crs").to_crs(4326)
            4326

            ```
        - Nothing anywhere gives `None`, so a caller can gate on it:
            ```python
            >>> from digitalearth.base.engines import engine_holder
            >>> engine_holder(object(), "to_crs") is None
            True

            ```
    """
    accessor = ENGINE_OF.get(method)
    if accessor is not None:
        holder = getattr(data, accessor, None)
        if holder is not None and hasattr(holder, method):
            return holder
    return data if hasattr(data, method) else None


def supports(data: Any, method: str) -> bool:
    """Say whether `data` can do `method`, on the flat surface or through its engine accessor.

    This is the replacement for a bare `hasattr(data, method)` capability gate: it keeps answering `True`
    across the pyramids 0.90 accessor move instead of quietly turning `False` and disabling the feature.

    Args:
        data: The object to test. Any type; duck-typed.
        method: The method name to look for, e.g. `"read_part"`.

    Returns:
        `True` when `engine_holder` finds a holder for `method`, otherwise `False`.

    Examples:
        - A raster that reprojects through its accessor still reads as capable:
            ```python
            >>> from digitalearth.base.engines import supports
            >>> class Spatial:
            ...     def to_crs(self, crs):
            ...         return crs
            >>> class Dataset:
            ...     spatial = Spatial()
            >>> supports(Dataset(), "to_crs")
            True

            ```
        - A plain array reports no such capability, so callers skip the warp:
            ```python
            >>> from digitalearth.base.engines import supports
            >>> import numpy as np
            >>> supports(np.arange(4.0), "to_crs")
            False

            ```

    See Also:
        engine_holder: Returns the object to call, for when the caller needs to make the call too.
    """
    return engine_holder(data, method) is not None
