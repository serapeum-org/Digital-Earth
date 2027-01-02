"""How a 3-D layer is described: its id, and the engine options the renderer draws it with.

A builder in this tier used to hand a mesh straight to the plotter, and what the layer *was* existed only inside
PyVista afterwards. Now each builder writes a :class:`~digitalearth.base.spec.LayerSpec` and the renderer draws
from it, which needs two small things this module provides.

**An id per layer.** Layers are addressed by id, not by position, so a builder that was not given a name gets
one: `terrain-1`, `point_cloud-2`. A name a caller gives is used as it is, suffixed when it is already taken.

**A place for the caller's keywords.** ``scene.terrain(dem, cmap="terrain", show_edges=True)`` passes its extra
keywords straight to PyVista, and they have to survive in the description or the renderer could not redraw the
layer. They live in :attr:`~digitalearth.base.spec.Symbology.props`, which holds JSON values — so an array
among them (a point cloud's `values`, a vector field's arrows) is stored as a **reference** to the object
rather than as a few hundred thousand numbers: :func:`ref` puts it in the process-local object registry and
:func:`resolved` reads it back. That keeps `to_dict()` small, and keeps what it writes a description rather
than a copy of the data.
"""

import uuid
from collections.abc import Mapping
from typing import Any

import numpy as np

from digitalearth.base.spec import DataRef, LayerTree, free_layer_id
from digitalearth.base.spec.layer import layer_name

__all__ = ["REFERENCE_KEY", "next_layer_id", "ref", "resolved"]

#: The key that marks a property holding a reference to an object rather than a value.
REFERENCE_KEY: str = "$ref"


def next_layer_id(tree: LayerTree, kind: str, name: Any = None) -> str:
    """Return the id a new layer takes.

    The ids are read off the **live tree**, which is what gives this tier the id lifetime all four now share:
    an id is reserved exactly as long as the layer is on the scene, and a name removed and asked for again is
    handed back unsuffixed (review R2-M9, and :func:`~digitalearth.base.spec.layer.free_layer_id`).

    Args:
        tree: The layers already in the scene, whose ids the new one must not clash with.
        kind: The layer's kind, used as the stem of a generated id.
        name: The caller's name for the layer, if any. Normalised by
            :func:`~digitalearth.base.spec.layer.layer_name`, so surrounding whitespace is dropped and a blank
            name means no name — this tier kept the padding and then crashed resolving the source it had
            registered under it (review R2-H4).

    Returns:
        `name` when it is a non-empty string and free, `name` suffixed (`"wells-2"`) when it is taken —
        through :func:`~digitalearth.base.spec.layer.free_layer_id`, the rule all four tiers share (#321) —
        else `"<kind>-<n>"` with the lowest `n` that is free. A `custom:pyvista` kind generates `custom-1`, since a
        colon cannot appear in the middle of an id.

    Raises:
        TypeError: if `name` is neither a string nor `None`. It was **silently ignored** here — `name=123`
            drew a layer called `terrain-1` — while the other three tiers refused it (review R2-L1).

    Examples:
        - An unnamed layer is numbered by its kind:
            ```python
            >>> from digitalearth.base.spec import LayerSpec, LayerTree
            >>> from digitalearth.three_d.core.layer import next_layer_id
            >>> next_layer_id(LayerTree(), "terrain")
            'terrain-1'

            ```
        - A name already on the scene is suffixed rather than replacing what is there:
            ```python
            >>> from digitalearth.base.spec import LayerSpec, LayerTree
            >>> from digitalearth.three_d.core.layer import next_layer_id
            >>> tree = LayerTree().add(LayerSpec("dem", "terrain"))
            >>> next_layer_id(tree, "terrain", "dem")
            'dem-2'

            ```
    """
    taken = set(tree.ids)
    asked = layer_name(name)
    if asked is not None:
        return free_layer_id(asked, taken.__contains__)
    stem = kind.split(":")[0]
    number = 1
    while f"{stem}-{number}" in taken:
        number += 1
    return f"{stem}-{number}"


def ref(obj: Any, *, name: str = "") -> dict[str, str]:
    """Return a property value that points at `obj` instead of copying it.

    Args:
        obj: The object to reference — an array of per-point values, a field of arrows.
        name: The key the object is held under in the object registry. A scene passes one inside its own
            namespace, which is what lets `close()` release the object with the rest of the scene's data.
            Left out, a key is generated outside every namespace and the object is held until the registry
            is cleared. A name already in use is taken over: it points at `obj` from then on.

    Returns:
        `{"$ref": "object:<id>"}`, a JSON value a figure can store, where `<id>` is `name` when one was
        given. The object stays in this process; a figure written to disk carries the reference, and reading
        it back in another process finds nothing, exactly as a custom layer's object does
        (:mod:`digitalearth.base.custom`).

    Examples:
        - An array is stored as a reference, and read back as itself:
            ```python
            >>> import numpy as np
            >>> from digitalearth.three_d.core.layer import ref, resolved
            >>> stored = ref(np.array([1.0, 2.0, 3.0]))
            >>> sorted(stored)
            ['$ref']
            >>> resolved(stored).tolist()
            [1.0, 2.0, 3.0]

            ```
        - A name is the key the reference carries:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.registry import forget_object
            >>> from digitalearth.three_d.core.layer import ref
            >>> stored = ref(np.array([1.0, 2.0]), name="demo-scene:cloud:values")
            >>> stored
            {'$ref': 'object:demo-scene:cloud:values'}
            >>> forget_object(stored["$ref"])

            ```
        - A name used twice points at the newer object, which is why a scene gives every array a key of its own:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.registry import forget_object
            >>> from digitalearth.three_d.core.layer import ref, resolved
            >>> first = ref(np.array([1.0]), name="demo-twice:values")
            >>> second = ref(np.array([2.0]), name="demo-twice:values")
            >>> resolved(first).tolist()
            [2.0]
            >>> forget_object(second["$ref"])

            ```

    See Also:
        resolved: reads the object a reference points at.
        stored_props: references every array among a builder's keywords, each under a name of its own.
    """
    return {REFERENCE_KEY: DataRef.to_object(obj, name=name).uri}


def resolved(value: Any) -> Any:
    """Return what a property value stands for, following a reference when it is one.

    Args:
        value: A property value, as stored in a layer's `Symbology.props`.

    Returns:
        The referenced object for ``{"$ref": ...}``, else `value` unchanged. A list is returned as a list, so a
        `levels=[0.5]` that a figure stored as a tuple reaches PyVista in the shape it expects.

    Raises:
        KeyError: if the reference names an object this process does not hold — a figure read back where the
            array it points at was never registered.

    Examples:
        - A plain value passes through:
            ```python
            >>> from digitalearth.three_d.core.layer import resolved
            >>> resolved("terrain")
            'terrain'

            ```
        - A stored tuple comes back as a list, which is what PyVista's keywords take:
            ```python
            >>> from digitalearth.three_d.core.layer import resolved
            >>> resolved((0.25, 0.5))
            [0.25, 0.5]

            ```
    """
    if isinstance(value, Mapping) and set(value) == {REFERENCE_KEY}:
        return DataRef(value[REFERENCE_KEY]).open()
    if isinstance(value, tuple):
        return list(value)
    return value


#: Keywords a drawer must NOT forward to ``add_mesh``: they configure the layer's silhouette outline (PV3),
#: which the renderer draws from the layer's own props after the drawer returns. :func:`drawing_props` strips
#: them so every drawer is covered in one place rather than each having to pop them.
_OUTLINE_KEYS = frozenset(
    {"outline", "outline_color", "outline_width", "outline_feature_angle"}
)


#: The keywords that say where a layer lies. The renderer reads them when it picks the layer's placement.
_PLACEMENT_KEYS = frozenset({"drape", "offset"})


def drawing_props(props: Mapping[str, Any]) -> dict[str, Any]:
    """Return a layer's stored properties as the keywords its builder was given.

    The outline keywords (:data:`_OUTLINE_KEYS`) are left out: they are not ``add_mesh`` keywords but the
    silhouette config the renderer reads straight off the layer's props (PV3), so forwarding them would make
    ``add_mesh`` raise on an unexpected keyword.

    Args:
        props: The layer's `Symbology.props`.

    Returns:
        A fresh dict with every reference resolved, every stored tuple back as a list, and the outline and
        placement keywords removed.

    Examples:
        - What a builder stored is what the renderer passes on (outline keywords excluded):
            ```python
            >>> import numpy as np
            >>> from digitalearth.three_d.core.layer import drawing_props, ref
            >>> stored = {"cmap": "terrain", "values": ref(np.array([1.0, 2.0])), "outline": True}
            >>> drawn = drawing_props(stored)
            >>> drawn["cmap"], drawn["values"].tolist(), "outline" in drawn
            ('terrain', [1.0, 2.0], False)

            ```
    """
    return {
        key: resolved(value)
        for key, value in dict(props).items()
        if key not in _OUTLINE_KEYS | _PLACEMENT_KEYS
    }


def stored_props(owner: str = "", /, **kwargs: Any) -> dict[str, Any]:
    """Return keywords in the form a layer stores them, referencing arrays rather than copying them.

    Args:
        owner: Whose arrays these are: a scene's object namespace and the layer's id, joined by a colon.
            Every array is then held under a key that starts with it, so forgetting the scene's namespace
            releases the array. Positional only, so it cannot be taken for one of the builder's keywords.
            Left out, each array is held outside every namespace.
        **kwargs: The builder's own keywords.

    Returns:
        A new dict where every numpy array is a reference (:func:`ref`) and everything else is the object that
        was given. With an owner, an array's key reads `<owner>:<keyword>:<unique part>`: the unique part is new
        on every call, so storing a layer again never repoints a reference an earlier figure holds.

    Examples:
        - A colormap is stored as it is; an array of values is stored as a reference:
            ```python
            >>> import numpy as np
            >>> from digitalearth.three_d.core.layer import stored_props
            >>> stored = stored_props(cmap="terrain", values=np.array([1.0, 2.0]))
            >>> stored["cmap"], sorted(stored["values"])
            ('terrain', ['$ref'])

            ```
        - An owner's arrays are held under the owner's name, and go when its namespace is forgotten:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.registry import forget_namespace
            >>> from digitalearth.three_d.core.layer import resolved, stored_props
            >>> stored = stored_props("demo-owner:cloud", values=np.array([1.0, 2.0]))
            >>> stored["values"]["$ref"].startswith("object:demo-owner:cloud:values:")
            True
            >>> forget_namespace("demo-owner")
            >>> resolved(stored["values"])
            Traceback (most recent call last):
                ...
            KeyError: ...

            ```
        - The owner is given by position, so a keyword called `owner` is stored like any other:
            ```python
            >>> from digitalearth.three_d.core.layer import stored_props
            >>> stored_props("demo-owner:cloud", owner="survey", cmap="terrain")
            {'owner': 'survey', 'cmap': 'terrain'}

            ```

    See Also:
        ref: the reference one array is stored as.
        drawing_props: the way back, from what a layer stores to the keywords its builder was given.
    """
    stored: dict[str, Any] = {}
    for key, value in kwargs.items():
        if isinstance(value, np.ndarray):
            # A key of its own for every registration, not one per layer id and keyword: a layer drawn again
            # under a name that was removed must not replace the array a figure captured earlier points at.
            name = f"{owner}:{key}:{uuid.uuid4().hex[:12]}" if owner else ""
            value = ref(value, name=name)
        stored[key] = value
    return stored
