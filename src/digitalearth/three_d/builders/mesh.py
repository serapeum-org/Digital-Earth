"""MeshMixin — the 3-D tier's unstructured-mesh builder (#546).

``trimesh`` draws a UGRID ``pyramids.netcdf.ugrid.mesh.Mesh2d`` — connectivity plus node coordinates — as one
PyVista ``PolyData`` surface: every face is fan-cut into triangles by pyramids (``Mesh2d.fan_triangles``), and
the triangles become the surface's cells. It is the 3-D sibling of the static ``tripcolor``, the interactive
``trimesh`` and the web ``trimesh`` renders, and like them it consumes the connectivity pyramids hands over
rather than re-triangulating anything itself.

**A ``MeshDataset`` is shaded by its plotted variable** (#557), the 3-D sibling of static ``tripcolor``: the
seam reads the per-node or per-face values off the shared ``MeshSource`` and hands them to ``trimesh`` as
``values``/``location``, which classifies them (one ``scheme``/``k``/``cmap`` paints the same classes as every
tier) and draws the surface unlit so each face's colour reads flat on a strict GL. A **bare ``Mesh2d``**, with
no value table, still takes one flat ``color`` — the geometry-only render the interactive and web tiers also
draw. The surface lies on the ground plane (``z=0``) by default; pass ``node_z`` to lift each node and read the
mesh as 3-D relief.

**CRS follows the tier's rule, not the web tier's.** The 3-D tier draws in whatever display CRS the scene
carries — it is not EPSG:4326-only — so a mesh that declares a CRS sets the scene's when it has none yet, and
is reprojected through pyramids (``pyramids.base.crs.reproject_coordinates``) only when the scene already draws
in a different one. A mesh with no declared CRS is drawn in its own coordinates, the same bargain every tier
strikes for an unreferenced mesh.

The layer is described from its source (the ``Mesh2d`` itself) and rebuilt by :func:`draw_trimesh`, so it owns
a ``LayerSpec`` and a slot in the figure like every other 3-D layer: it is in ``layer_ids``, and is removable,
hideable and re-describable by id. numpy is imported lazily and PyVista only inside the drawer; importing the
tier needs neither.

**The ``Mesh2d`` is held as an in-memory object source, not recorded as values**, so the layer redraws in this
process (``Scene3D.from_figure(scene.figure_spec)``) but a mesh scene cannot be ``figure_spec.to_dict()``-d or
``save_bundle``-d — the same object-source limitation an in-memory-sourced ``terrain`` has. This diverges on
purpose from the web tier, whose :class:`~digitalearth.web.builders.mesh.MeshMixin` records the triangle rings
as plain values precisely so its layer survives a JSON round trip; the 3-D tier keeps the connectivity on the
``Mesh2d`` and triangulates at draw time instead.
"""

from dataclasses import replace as with_fields
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.three_d.builders.model_files import MODEL_FILES, read_model
from digitalearth.three_d.core.layer import drawing_props

#: The flat colour a mesh's faces take when the caller names none. A soft steel blue; a bare ``Mesh2d`` has no
#: value table to shade by, so this is the honest default the interactive and web UGRID paths also use.
MESH_FILL_COLOR = "lightsteelblue"

#: The colour the triangle edges are drawn in, so the mesh's connectivity reads over the fill.
MESH_EDGE_COLOR = "gray"

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


class MeshMixin(_MixinBase):
    """Adds the unstructured-mesh builder :meth:`trimesh` to a :class:`~digitalearth.three_d.scene3d.Scene3D`.

    A capability mixin of :class:`~digitalearth.three_d.scene3d.Scene3D`: it is only ever composed into that
    scene class, never instantiated or subclassed on its own. Its one method reaches the plotter, the layer
    registry and the display CRS — and the sibling mixins' methods — through ``self``, and only the
    composition supplies those.

    The ``if TYPE_CHECKING`` base declared above the class is what records that contract for a type checker: it
    resolves each ``self.<attr>`` against :class:`~digitalearth.three_d.core.base.Scene3DBase`, the state
    ``Scene3D`` inherits. At runtime that base is plain ``object``, so composing this mixin leaves the
    ``Scene3D`` MRO exactly what it was before the annotation.

    See Also:
        digitalearth.three_d.scene3d.Scene3D: the composition that supplies the state this method uses.
        digitalearth.three_d.builders.flat.FlatMixin.polygons: the flat-fill builder this surface is drawn
            beside on the ground plane.
    """

    def trimesh(
        self,
        mesh: Any,
        *,
        values: Any = None,
        location: str = "node",
        relief: Any = None,
        node_z: Any = None,
        source_crs: Any = None,
        color: Any = MESH_FILL_COLOR,
        opacity: float | None = None,
        show_edges: bool = True,
        edge_color: Any = MESH_EDGE_COLOR,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Draw a UGRID mesh's triangulated faces as one PyVista surface (#546).

        The 3-D sibling of the static ``tripcolor`` and the interactive and web ``trimesh`` renders. The
        connectivity is the mesh's own — pyramids fan-cuts every face (triangle, quad or larger) into
        triangles — so nothing is re-triangulated here; the triangles become the cells of a single
        ``pyvista.PolyData``. A mesh that declares a CRS is placed in the scene's display CRS first (see
        :func:`draw_trimesh`).

        Pass ``values`` to shade the surface by a node- or face-located variable (#557) — the 3-D sibling of
        static ``tripcolor``; ``quickmap`` fills them in from the ``MeshDataset``. With no ``values`` the
        surface takes one flat ``color``, the geometry-only render the interactive and web tiers draw.

        Args:
            mesh: A pyramids ``Mesh2d`` — anything exposing ``node_x`` / ``node_y`` / ``fan_triangles``, and
                optionally a ``crs`` to reproject from. This is what
                :func:`~digitalearth.api._mesh_of` hands over when ``quickmap`` routes a ``MeshDataset`` here.
            values: The values to shade the surface by — one per node, or one per **fan-triangle** for
                ``location="face"`` (the shape ``quickmap`` passes, having spread a ``MeshDataset``'s per-face
                values to its triangles); ``None`` (default) draws the flat ``color``. A length that matches
                neither the node count nor the fan-triangle count is refused, naming both.
            location: ``"node"`` (the default) or ``"face"`` — whether ``values`` sit on the nodes (smooth
                shading) or on the fan triangles (flat per-face shading), aligned with the geometry's
                drop/re-index of off-view faces.
            relief: Lift the surface by its own value so coloured data reads as 3-D relief — ``True`` raises
                each node to its value, a number exaggerates by that factor. A node-located mesh lifts each node
                exactly; a **face**-located one is reduced to the nodes first (#569) — by ``relief_reduce``,
                below — so ``relief=True`` warps the cell-centred fields drivers produce without a hand-rolled
                ``node_z``. ``None`` (default) leaves the surface flat (or at an explicit ``node_z``); a mesh
                carrying no ``values`` at all has nothing to lift by and is refused. ``quickmap`` passes a
                caller's ``relief=`` through. Note the reduction runs over the whole mesh, so a boundary node
                shared with an off-view face blends that face even though the geometry later drops it.
            source_crs: The CRS the mesh's coordinates are in, so the surface reprojects into the scene's
                display CRS. ``quickmap`` fills it from the ``MeshDataset`` (whose wrapper, not its bare
                ``Mesh2d``, carries the CRS); a direct caller with a CRS-tagged ``Mesh2d`` can leave it
                ``None`` and the mesh's own ``crs`` is used.
            node_z: The elevation each node is lifted to, read as 3-D relief. ``None`` (default) lays the
                surface flat on the ground plane (``z=0``); a scalar lifts every node to one height; a
                per-node array (one value per node, in mesh order) gives the surface its own relief.
            color: The flat colour the faces are filled with — any PyVista colour (a name or an RGB) —
                defaulting to :data:`MESH_FILL_COLOR`.
            opacity: Surface opacity in ``[0, 1]``; ``None`` leaves the engine default.
            show_edges: Whether the triangle edges are drawn, so the mesh's connectivity reads over the fill.
            edge_color: The colour the edges are drawn in; defaults to :data:`MESH_EDGE_COLOR`.
            name: The caller's own name for the layer, used as its id and label; ``None`` (default) numbers
                it by kind (``trimesh-1``, ``trimesh-2``, …), and a name already on the scene is suffixed.
            visible: Whether the layer is drawn when added. ``False`` adds it hidden but described, so
                ``set_visible(id, True)`` later reveals it without a rebuild.
            **kwargs: The classification styling, then forwarded to :meth:`pyvista.Plotter.add_mesh`.
                ``cmap`` is the colormap the ``values`` are shaded through (default ``"viridis"``, ignored when
                ``values`` is ``None``); ``scheme`` is how they are classified — ``None`` (default) for a
                continuous ramp, ``"categorical"`` or a ``classify`` scheme name, so one ``scheme``/``k``/``cmap``
                paints the same classes as on every other tier; ``k`` is the number of classes for a graduated
                ``scheme`` (default ``5``). ``relief_reduce`` chooses how a **face**-located ``relief`` averages
                each face's value onto the nodes — ``"face"`` (default) a true per-face mean, independent of the
                fan-cut, or ``"triangle"`` the per-fan-triangle (VTK cell→point) mean; it is ignored for a
                node-located or non-relief mesh. ``warp_by`` is a per-node scalar field that warps the surface
                with ``pyvista.PolyData.warp_by_scalar``: unlike ``node_z`` / ``relief`` (which *set* z), it
                **adds** ``value * warp_factor`` to each node's existing z, composing a second field on top of a
                base elevation; ``warp_factor`` (default ``1.0``) scales it. ``warp_vector`` is a per-node
                ``(node_count, 3)`` field that displaces each node by its vector (also scaled by
                ``warp_factor``) with ``warp_by_vector``, so a node can move in x and y as well as z, and it wins
                over ``warp_by`` when both are given. A warp field whose shape is not one value / one 3-vector
                per node is refused. On a value-shaded mesh ``scalars`` and ``lighting`` are set by
                the builder (the values are the scalars, drawn unlit), so passing them here collides with those;
                shade with ``values``/``cmap`` and leave them alone. ``outline=True`` traces a silhouette
                around the surface (PyVista's ``add_silhouette``) — the 3-D counterpart of a polygon stroke —
                with optional ``outline_color`` / ``outline_width`` / ``outline_feature_angle``; the outline is
                recorded on the layer and hides and removes with it. These outline keywords are intercepted for
                the silhouette and not forwarded to ``add_mesh``. ``outline=`` is a general layer keyword, so it
                works the same way on the vector and buildings builders.

        Returns:
            The registered actor, or ``None`` when the mesh placed no drawable face (see ``strict``).

        Examples:
            - Draw the two-face fixture mesh headless and read back the surface it built (needs the ``3d``
              extra, so the block is skipped without it):
                ```python
                >>> import numpy as np                                            # doctest: +SKIP
                >>> from pyramids.netcdf.ugrid.connectivity import Connectivity    # doctest: +SKIP
                >>> from pyramids.netcdf.ugrid.mesh import Mesh2d                   # doctest: +SKIP
                >>> from digitalearth.three_d import Scene3D                       # doctest: +SKIP
                >>> mesh = Mesh2d(                                                 # doctest: +SKIP
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0, 0.5]),
                ...     face_node_connectivity=Connectivity(
                ...         data=np.array([[0, 1, 2, 3], [1, 4, 2, -1]]),
                ...         fill_value=-1,
                ...         cf_role="face_node_connectivity",
                ...         original_start_index=0,
                ...     ),
                ... )
                >>> scene = Scene3D(off_screen=True)                              # doctest: +SKIP
                >>> _ = scene.trimesh(mesh, name="bed")                           # doctest: +SKIP
                >>> scene.layers[0][0].n_cells, scene.layer_ids                   # doctest: +SKIP
                (3, ['bed'])
                >>> scene.close()                                                 # doctest: +SKIP

                ```

        See Also:
            digitalearth.three_d.builders.terrain.TerrainMixin.terrain: the gridded-relief builder a mesh
                surface is the unstructured counterpart of.
        """
        # The classification styling rides in **kwargs (the repo convention for styling kwargs like `cmap`),
        # not as explicit parameters — this keeps `trimesh` under SonarCloud's parameter-count limit (S107)
        # while the semantic inputs (values/location/relief/node_z/source_crs) stay explicit. The defaults
        # match what `draw_trimesh` applies when it later pops them back off the layer's props.
        cmap = kwargs.pop("cmap", "viridis")
        scheme = kwargs.pop("scheme", None)
        k = kwargs.pop("k", 5)
        relief_reduce = kwargs.pop("relief_reduce", "face")
        # The warp keywords ride in **kwargs too (like `cmap`/`relief_reduce`), so `trimesh` stays under
        # SonarCloud's parameter-count limit (S107); the drawer pops them back off the layer's props.
        warp_by = kwargs.pop("warp_by", None)
        warp_factor = kwargs.pop("warp_factor", 1.0)
        warp_vector = kwargs.pop("warp_vector", None)
        if relief_reduce not in ("face", "triangle"):
            raise ValueError(
                f"relief_reduce={relief_reduce!r} is not 'face' or 'triangle'; it chooses how a face-located "
                "relief averages each face's value onto the nodes"
            )
        if values is not None:
            # Before the layer is built, and so before `_mesh_surface` would adopt the mesh's CRS, so a
            # wrong-length call leaves the scene untouched (review L4).
            check_mesh_values(mesh, values, location)
        if relief and node_z is None:
            import numpy as np

            # "Lift by the value" (#557/#569): raise each node to its own value so a coloured surface reads as
            # 3-D relief. `False`/`0` mean no relief (truthiness, not `is not None`). A node-located value lifts
            # each node exactly; a face-located one is reduced to the nodes first by averaging the incident
            # faces (#569), so `relief=True` "just works" for the cell-centred meshes drivers produce. Only a
            # mesh carrying no value at all has nothing to lift by and is refused.
            if values is None:
                raise ValueError(
                    "relief= lifts each node by its own value, so it needs a values-carrying mesh; "
                    "pass node_z= for an explicit relief"
                )
            heights = (
                np.asarray(values, dtype="float64")
                if location == "node"
                else _face_values_to_nodes(mesh, values, how=relief_reduce)
            )
            node_z = heights * (1.0 if relief is True else float(relief))
        _validate_warp(mesh, warp_by, warp_vector)
        return self._add_described_layer(
            kind="mesh",
            data=mesh,
            name=name,
            visible=visible,
            encodings=_mesh_color_encoding(values, scheme, k, cmap),
            values=values,
            location=location,
            cmap=cmap,
            scheme=scheme,
            k=k,
            node_z=node_z,
            warp_by=warp_by,
            warp_factor=warp_factor,
            warp_vector=warp_vector,
            source_crs=source_crs,
            color=color,
            opacity=opacity,
            show_edges=show_edges,
            edge_color=edge_color,
            **kwargs,
        )

    def import_gltf(
        self,
        path: Any,
        *,
        name: Any = None,
        visible: bool = True,
    ) -> Any:
        """Draw a textured glTF / GLB model as one layer, keeping its materials and textures (CM-8).

        The textured counterpart of :meth:`~digitalearth.three_d.builders.vector.VectorMixin.buildings`. A
        semantic ``FeatureCollection`` carries geometry and a ``surface_type`` column but **no appearance** —
        ``pyramids-citymodels`` drops materials and textures on the flatten path and keeps them only on its
        mesh exports (``to_gltf(materials=True)``, 3D-Tiles). So a *textured* desktop city view reads that
        exported glTF, not the ``FeatureCollection``: this imports it through VTK's glTF importer
        (:meth:`pyvista.Plotter.import_gltf`), which binds each surface's PBR material and texture — where
        :func:`pyvista.read` returns geometry only and drops them.

        The model is a first-class layer like every other. Its source is the file ``path``, recorded as a
        reference, so the figure round-trips to disk and a bundle reload redraws it (unlike a caller mesh, an
        in-memory source cannot) — and it is in ``layer_ids``, hideable and removable by id. The imported
        surfaces are grouped under one assembly, so the layer toggles and removes as a unit, and it is redrawn
        from the path on a grid or bundle reload like any described layer.

        Args:
            path: A filesystem path to a ``.gltf`` / ``.glb`` model — typically ``pyramids-citymodels``'
                ``to_gltf(materials=True)`` export of the same city model
                :meth:`~digitalearth.three_d.builders.vector.VectorMixin.buildings` draws untextured.
            name: The layer's name; ``None`` numbers it by kind.
            visible: Whether the layer is drawn when it is added.

        Returns:
            The registered :class:`pyvista.Actor` grouping the model's surfaces, or ``None`` when the model
            held no drawable surface and the scene is not ``strict``.
        """
        import os

        # The path is recorded as a plain prop, not a figure source: a glTF model draws from no pyramids
        # source, so (like a UGRID `trimesh`'s recorded rings) the path on the layer is all the drawer needs,
        # and the layer round-trips through a stored figure because a path string serialises cleanly.
        return self._add_described_layer(
            kind="gltf",
            path=os.fspath(path),
            name=name,
            visible=visible,
        )

    def import_model(self, path: Any, *, name: Any = None, visible: bool = True) -> Any:
        """Import a 3-D model file as one layer, choosing the reader by file suffix (PV4).

        The general form of :meth:`import_gltf`: ``.gltf`` / ``.glb`` keep their PBR materials and textures
        (VTK's glTF importer), while ``.obj``, ``.wrl`` / ``.vrml`` and ``.3ds`` import geometry through VTK's
        OBJ / VRML / 3DS importers. ``.stl`` and ``.ply`` are single-mesh formats with no scene graph, so they
        are read with :func:`pyvista.read` and added as one mesh rather than a grouped assembly. Like
        :meth:`import_gltf` the model is a path-sourced layer — hideable, removable by id, and
        bundle-round-tripping, since the path string serialises cleanly. The scene-importer formats group their
        surfaces under one assembly, so the layer toggles and removes as a unit.

        FBX (`.fbx`), COLLADA (`.dae`) and 3MF (`.3mf`) need the `models` extra, `pip install digitalearth[models]`. They
        arrive in metres, upright, and in their own colours and pictures. Left out are their animations, pictures packed
        inside the file, and all but one of the colours of a 3MF object. A file with loose lines or edges is refused,
        except for the ones COLLADA lists as such, which are passed over.

        The other formats are drawn as they are written. In glTF that is with y up, where a scene has z up;
        :meth:`place_model` stands such a model upright, and puts any model on the map.

        Args:
            path: A filesystem path whose suffix is one of ``.gltf``, ``.glb``, ``.obj``, ``.wrl``, ``.vrml``,
                ``.3ds`` (scene importers), ``.stl`` / ``.ply`` (single-mesh reads), `.fbx`, `.dae` and `.3mf`, or one
                of VTK's own files: `.vtk`, `.vtp`, `.vtu`, `.vts`, `.vti`, `.vtr` or `.vtm`. Those are drawn by the
                values they hold.
            name: The layer's name; ``None`` numbers it by kind.
            visible: Whether the layer is drawn when it is added.

        Returns:
            The registered actor grouping the model's surfaces, or ``None`` when the model held no drawable
            surface and the scene is not ``strict``.

        Raises:
            ValueError: when ``path``'s suffix is not one these importers read, or the file is no such model.
            FileNotFoundError: when a glTF, FBX, COLLADA or 3MF file is not there.
            ImportError: when the file needs the `models` extra and it is not installed.

        Examples:
            - Import a one-triangle OBJ model as a layer (``chr(10)`` is the line separator, so the OBJ's own
              newlines are not embedded in this docstring):
                ```python
                >>> import os, tempfile
                >>> from digitalearth.three_d import Scene3D
                >>> path = os.path.join(tempfile.mkdtemp(), "tri.obj")
                >>> rows = ["v 0 0 0", "v 1 0 0", "v 0 1 0", "f 1 2 3"]
                >>> _ = open(path, "w").write(chr(10).join(rows) + chr(10))
                >>> scene = Scene3D(off_screen=True)
                >>> scene.import_model(path) is not None
                True
                >>> scene.close()

                ```

        See Also:
            import_gltf: the glTF/GLB-only form, kept for its textured-city-model intent.
        """
        import os

        suffix = os.path.splitext(os.fspath(path))[1].lower()
        known = {*_MODEL_IMPORTERS, *_MESH_READERS, *MODEL_FILES}
        if suffix not in known:
            raise ValueError(
                f"import_model() cannot import a {suffix!r} file; supported suffixes are {sorted(known)}"
            )
        return self._add_described_layer(
            kind="gltf",
            path=os.fspath(path),
            name=name,
            visible=visible,
        )

    def place_model(self, layer_id: str, transform: Any) -> Self:
        """Put an imported model somewhere in the scene.

        Args:
            layer_id: The model, drawn by :meth:`import_model` or :meth:`import_gltf`.
            transform: The 4 by 4 matrix from the model's own coordinates to the scene's, or `None` to put it back where
                its file says.

        Returns:
            This scene.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer is not an imported model, or the matrix is not 4 by 4.

        See Also:
            digitalearth.three_d.app.interaction.InteractionMixin.move_model: Let the viewer do it.
        """
        layer = _checked_model(self, layer_id, "place_model")
        props = {k: v for k, v in layer.symbology.props.items() if k != "transform"}
        if transform is not None:
            matrix = np.asarray(transform, dtype="float64")
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError(
                    f"place_model() needs a 4 by 4 matrix of numbers, got shape {matrix.shape}"
                )
            props["transform"] = matrix.tolist()
        placed = with_fields(layer, symbology=with_fields(layer.symbology, props=props))
        # Written down without the redraw a changed layer gets, which would read the file again.
        self._figure = self._figure_with(layers=self._figure.layers.replace(placed))
        put_model(self.actor_of(layer_id), transform)
        self.renderer.settle_lifts(self._figure)
        return self

    def model_animations(self, layer_id: str) -> dict[str, float]:
        """Return the animations an imported glTF model holds.

        Args:
            layer_id: The model.

        Returns:
            How long each lasts, in seconds, by name. Empty for a model that does not move.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer is not an imported model.
        """
        _checked_model(self, layer_id, "model_animations")
        return _animations(self._model_importers.get(layer_id))

    def pose_model(
        self, layer_id: str, seconds: float, *, animation: str | None = None
    ) -> Self:
        """Move an imported glTF model to a moment of its animation, such as a turning wind turbine or an opening gate.

        Call it for each frame of `record()`, `export_html(frames=)` or a dashboard's time slider.

        Args:
            layer_id: The model.
            seconds: The moment. After the end it starts again.
            animation: Which one, by name. `None` is the first.

        Returns:
            This scene.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer is not an imported model, or has no such animation.

        See Also:
            model_animations: Which animations there are, and how long they last.
        """
        layer = _checked_model(self, layer_id, "pose_model")
        lengths = self.model_animations(layer_id)
        name = next(iter(lengths), None) if animation is None else animation
        if name not in lengths:
            raise ValueError(
                f"model {layer_id!r} has no animation {name!r}; it has {sorted(lengths)}"
                if lengths
                else f"model {layer_id!r} has no animations"
            )
        pose = {"animation": name, "seconds": float(seconds)}
        props = {**layer.symbology.props, "pose": pose}
        posed = with_fields(layer, symbology=with_fields(layer.symbology, props=props))
        self._figure = self._figure_with(layers=self._figure.layers.replace(posed))
        _pose(self._model_importers[layer_id], pose)
        self.plotter.render()
        return self


def _animations(importer: Any) -> dict[str, float]:
    """Return how long each animation of a model lasts, by name.

    Args:
        importer: What read the model, or `None` for a format without animations.
    """
    import vtk

    lengths = {}
    for index in range(0 if importer is None else importer.GetNumberOfAnimations()):
        span, steps = [0.0, 0.0], vtk.reference(0)
        importer.GetTemporalInformation(index, 1.0, steps, span, vtk.vtkDoubleArray())
        lengths[importer.GetAnimationName(index) or f"animation {index}"] = span[1]
    return lengths


def _pose(importer: Any, pose: Any) -> None:
    """Move a model's parts to a moment of one of its animations.

    Args:
        importer: What read the model.
        pose: The `animation`'s name and the `seconds`.
    """
    lengths = _animations(importer)
    for index, name in enumerate(lengths):
        if name == pose["animation"]:
            importer.EnableAnimation(index)
        else:
            importer.DisableAnimation(index)
    length, seconds = lengths[pose["animation"]], pose["seconds"]
    # The very end is a moment of its own, not the start of the next turn.
    if length and seconds > length:
        seconds %= length
    importer.UpdateAtTimeValue(seconds)


def _checked_model(scene: Any, layer_id: str, caller: str) -> Any:
    """Return an imported model's layer, refusing one that the map places.

    Args:
        scene: The scene.
        layer_id: The layer.
        caller: The verb, for the refusal.

    Raises:
        ValueError: when the layer is not an imported model.
    """
    layer = scene.get_layer(layer_id)
    if layer.kind != "gltf":
        raise ValueError(
            f"{caller}() moves imported models; layer {layer_id!r} is a {layer.kind!r}, whose place comes from its data"
        )
    return layer


def put_model(actor: Any, transform: Any) -> None:
    """Move a model that is already drawn.

    Args:
        actor: The model's actor, or the assembly of its parts.
        transform: Its 4 by 4 matrix, or `None` for none.
    """
    import vtk

    matrix = vtk.vtkMatrix4x4()
    if transform is not None:
        matrix.DeepCopy(np.asarray(transform, dtype="float64").ravel())
    actor.SetUserMatrix(matrix)


#: File suffix → the :class:`pyvista.Plotter` importer that reads it. glTF/GLB keep PBR materials and textures;
#: the rest import geometry. :meth:`MeshMixin.import_model` and :func:`draw_gltf` dispatch on the suffix (PV4).
_MODEL_IMPORTERS = {
    ".gltf": "import_gltf",
    ".glb": "import_gltf",
    ".obj": "import_obj",
    ".wrl": "import_vrml",
    ".vrml": "import_vrml",
    ".3ds": "import_3ds",
}

#: Single-mesh file suffixes :meth:`MeshMixin.import_model` reads with :func:`pyvista.read` → ``add_mesh``
#: rather than a VTK scene importer: STL and PLY carry one mesh and no scene graph, so there is nothing to
#: group into an assembly — the read mesh is the layer's one actor (PX3).
_MESH_READERS = {
    ".stl",
    ".ply",
    # VTK's own files, as other VTK programs write them. They are drawn by the values they hold.
    ".vtk",
    ".vtp",
    ".vtu",
    ".vts",
    ".vti",
    ".vtr",
    ".vtm",
}


def check_mesh_values(mesh: Any, values: Any, location: str) -> None:
    """Refuse values that do not fit a mesh.

    Args:
        mesh: The mesh.
        values: One number per node, or per fan triangle.
        location: `"node"` or `"face"`: which of the two they are.

    Raises:
        ValueError: when there is another number of them.
    """
    count = np.asarray(values).shape[0]
    unit, expected = (
        ("fan-triangle", len(mesh.fan_triangles))
        if location == "face"
        else ("node", len(mesh.node_x))
    )
    if count != expected:
        raise ValueError(
            f"location={location!r} needs one value per {unit} ({expected}), got {count}; quickmap "
            f"spreads a MeshDataset's face values to triangles, so a direct call must match too"
        )


def _validate_warp(mesh: Any, warp_by: Any, warp_vector: Any) -> None:
    """Refuse a warp field whose shape is not one value (or one 3-vector) per node (PV5).

    Validated before the layer is built — like the shading values — so a wrong shape leaves the scene
    untouched. ``warp_vector`` wins over ``warp_by`` when both are passed (the drawer applies the vector warp
    and skips the scalar one), but both are shape-checked here regardless.

    Args:
        mesh: The mesh being warped; its node count sets the expected length.
        warp_by: A per-node scalar field, or ``None`` for no scalar warp.
        warp_vector: A per-node ``(node_count, 3)`` vector field, or ``None`` for no vector warp.

    Raises:
        ValueError: when ``warp_by`` is not shape ``(node_count,)`` or ``warp_vector`` is not
            ``(node_count, 3)``.
    """
    if warp_by is None and warp_vector is None:
        return
    import numpy as np

    nodes = len(mesh.node_x)
    if warp_by is not None and np.asarray(warp_by).shape != (nodes,):
        raise ValueError(
            f"warp_by must be one scalar per node ({nodes},), got {np.asarray(warp_by).shape}"
        )
    if warp_vector is not None and np.asarray(warp_vector).shape != (nodes, 3):
        raise ValueError(
            f"warp_vector must be one 3-vector per node ({nodes}, 3), got "
            f"{np.asarray(warp_vector).shape}"
        )


def _mesh_color_encoding(values: Any, scheme: Any, k: int, cmap: Any) -> Any:
    """Return the colour encoding a value-shaded mesh publishes, or ``None`` for a flat one (#557).

    The mesh's colour comes from a value per node or per face, so a key over it describes that variable —
    recorded on the layer (order 24) rather than rebuilt from whatever was drawn last, the same way the point
    cloud and choropleth publish theirs. A mesh with no ``values`` colours by nothing and publishes no key.

    Args:
        values: The per-node or per-face value array the mesh is shaded by, or ``None`` for a flat fill.
        scheme: How the values are classified, or ``None`` for a continuous ramp.
        k: How many classes a graduated ``scheme`` cuts.
        cmap: The colormap the ramp / classes come from.

    Returns:
        ``{"color": Encoding}`` naming the ``value`` scalar the drawer binds on the surface and carrying the
        scale the values are cut into, or ``None`` when the mesh shades by nothing.
    """
    if values is None:
        return None
    import numpy as np

    from digitalearth.base.spec import Encoding
    from digitalearth.three_d.builders.vector import VALUE
    from digitalearth.three_d.legends.legend import color_scale

    column = np.asarray(values)
    return {
        "color": Encoding.by_field(
            "color", VALUE, scale=color_scale(column, scheme=scheme, k=k, cmap=cmap)
        )
    }


def _elevation(node_z: Any, count: int) -> Any:
    """Return the z coordinate for every node, from the builder's ``node_z`` argument.

    Args:
        node_z: ``None`` for a flat surface, a scalar lifting every node to one height, or a per-node array
            (one value per node, in mesh order).
        count: The number of nodes, so a flat or scalar elevation is broadcast to the right length.

    Returns:
        A ``(count,)`` float array of node elevations.

    Raises:
        ValueError: when ``node_z`` is an array whose length is not ``count`` — a relief that does not match
            the mesh is a caller error, caught here naming both lengths rather than failing deep in VTK.
    """
    import numpy as np

    if node_z is None:
        return np.zeros(count, dtype="float64")
    array = np.asarray(node_z, dtype="float64")
    if array.ndim == 0:
        return np.full(count, float(array), dtype="float64")
    if array.shape[0] != count:
        raise ValueError(
            f"node_z has {array.shape[0]} values but the mesh has {count} nodes; pass one elevation per "
            "node (in mesh order) or a single scalar"
        )
    return array


def _scatter_mean(indices: Any, values: Any, size: int) -> Any:
    """Mean of ``values`` grouped by ``indices`` into ``size`` bins, skipping non-finite values (#569).

    The building block of both relief reductions: ``np.add.at`` accumulates the repeated indices (a node or
    face touched several times) that plain fancy-indexing would overwrite, and a bin no finite value lands in
    is left at ``0`` rather than a divide-by-zero ``NaN``. Non-finite values (dry-cell ``NaN``/fill) are
    dropped from both the sum and the count, so one dry cell contributes nothing instead of poisoning its bin.

    Args:
        indices: The bin each value falls in, one per value (flattened).
        values: The values to average, aligned with ``indices``; non-finite entries are ignored.
        size: How many bins the result has.

    Returns:
        A ``(size,)`` float array of per-bin means, ``0`` where a bin received no finite value.
    """
    import numpy as np

    indices = np.asarray(indices, dtype=np.intp)
    values = np.asarray(values, dtype="float64")
    finite = np.isfinite(values)
    sums = np.zeros(size, dtype="float64")
    counts = np.zeros(size, dtype="float64")
    np.add.at(sums, indices[finite], values[finite])
    np.add.at(counts, indices[finite], 1.0)
    return np.divide(
        sums, counts, out=np.zeros(size, dtype="float64"), where=counts > 0
    )


def _face_values_to_nodes(mesh: Any, values: Any, how: str = "face") -> Any:
    """Reduce per-fan-triangle values to a per-node height, for warping a face mesh into relief (#569).

    ``relief=`` lifts each node by a value, but a cell-centred mesh — the norm for hydrodynamic / finite-volume
    output (water level, depth, velocity are stored per face) — carries its values on the faces, not the nodes,
    so a face value must be reduced to the nodes before the surface can be warped. ``values`` arrives as one
    value per **fan-triangle** (``quickmap`` spreads a ``MeshDataset``'s per-face values across the triangles
    each face was cut into, and :meth:`MeshMixin.trimesh` has checked the length), aligned with
    ``mesh.fan_triangles``. Two reductions are offered, chosen by ``how``:

    - ``"face"`` (the default): each node is lifted to the mean of the distinct **faces** touching it. A face's
      fan-triangles are collapsed back to one contribution per node (via ``mesh.face_node_connectivity``), so a
      quad counts once however many triangles it was cut into. This is a true cell→node average, independent of
      pyramids' arbitrary fan-cut, and is what a cell-centred field means by "the value of the cells around a
      point".
    - ``"triangle"``: each node is lifted to the mean of the **fan-triangles** touching it — the unweighted
      cell→point step VTK applies to the already-triangulated surface. Simpler, but a non-triangular face is
      weighted by how many triangles it was cut into, so a shared node's height depends on the fan-cut.

    Non-finite face values (dry-cell ``NaN``/fill) contribute nothing to a node's mean in either mode (see
    :func:`_scatter_mean`), so one dry cell does not drag its wet neighbours' heights to ``NaN``. A node touched
    by no (finite-valued) face stays at ``0``.

    Args:
        mesh: The pyramids ``Mesh2d`` being warped — ``fan_triangles`` gives each triangle's node triple,
            ``node_x`` the node count, and ``face_node_connectivity`` (``"face"`` mode) each face's nodes.
        values: One value per fan-triangle, in ``mesh.fan_triangles`` order (the face-located shading array).
        how: ``"face"`` (per-face mean, the default) or ``"triangle"`` (per-fan-triangle mean).

    Returns:
        A ``(n_nodes,)`` float array of per-node heights, ``0`` where no finite-valued face touches the node.

    Examples:
        - The default per-face mode collapses each face's fan-triangles back to the face, so a quad and a
          triangle sharing a node lift it to the mean of the two faces (15), not the fan-weighted 13.33:
            ```python
            >>> import numpy as np
            >>> from types import SimpleNamespace
            >>> conn = SimpleNamespace(
            ...     data=np.array([[0, 1, 2, 3], [1, 4, 2, -1]]),
            ...     nodes_per_element=lambda: np.array([4, 3]),
            ... )
            >>> mesh = SimpleNamespace(
            ...     fan_triangles=np.array([[0, 1, 2], [0, 2, 3], [1, 4, 2]]),
            ...     node_x=np.zeros(5),
            ...     face_node_connectivity=conn,
            ... )
            >>> _face_values_to_nodes(mesh, np.array([10.0, 10.0, 20.0])).tolist()
            [10.0, 15.0, 15.0, 10.0, 20.0]

            ```
        - The per-triangle mode averages the fan-triangles touching each node — the shared node blends both:
            ```python
            >>> import numpy as np
            >>> from types import SimpleNamespace
            >>> mesh = SimpleNamespace(
            ...     fan_triangles=np.array([[0, 1, 2], [1, 2, 3]]), node_x=np.zeros(4)
            ... )
            >>> _face_values_to_nodes(mesh, np.array([10.0, 20.0]), how="triangle").tolist()
            [10.0, 15.0, 15.0, 20.0]

            ```
        - A node no triangle touches has nothing to average, so it stays at ``0``:
            ```python
            >>> import numpy as np
            >>> from types import SimpleNamespace
            >>> lone = SimpleNamespace(fan_triangles=np.array([[0, 1, 2]]), node_x=np.zeros(4))
            >>> _face_values_to_nodes(lone, np.array([5.0]), how="triangle").tolist()
            [5.0, 5.0, 5.0, 0.0]

            ```
    """
    import numpy as np

    column = np.asarray(values, dtype="float64")
    node_count = len(mesh.node_x)
    if how == "triangle":
        triangles = np.asarray(mesh.fan_triangles, dtype=np.intp)
        if triangles.ndim != 2 or triangles.shape[0] == 0:
            # A mesh with no fan-triangle places nothing to warp; there is no node to lift.
            return np.zeros(node_count, dtype="float64")
        indices = triangles.ravel()
        return _scatter_mean(indices, np.repeat(column, triangles.shape[1]), node_count)
    # "face": collapse each face's fan-triangles back to the face, then average the distinct faces per node.
    connectivity = mesh.face_node_connectivity
    faces = np.asarray(connectivity.data, dtype=np.intp)
    triangles = np.asarray(mesh.fan_triangles, dtype=np.intp)
    per_face = np.clip(np.asarray(connectivity.nodes_per_element()) - 2, 0, None)
    face_of_triangle = np.repeat(np.arange(len(per_face), dtype=np.intp), per_face)
    # The regroup trusts that the triangulation is face-major in face-index order. A count match alone cannot
    # catch a reorder (base's `_fan_values` documents exactly this), so verify each fan group leads with its
    # own face's first node — the same check `_fan_values` uses for the inverse spread. If the values are not
    # face-grouped (e.g. a direct caller's genuinely per-triangle array), fall back to the triangle reduction
    # rather than mis-group them into the wrong faces and warp the surface wrongly.
    face_major = (
        faces.ndim == 2
        and triangles.ndim == 2
        and int(per_face.sum()) == column.shape[0]
    )
    if face_major:
        face_major = np.array_equal(triangles[:, 0], np.repeat(faces[:, 0], per_face))
    if not face_major:
        return _face_values_to_nodes(mesh, values, how="triangle")
    # Recover one value per face, then lift every node by the mean of the distinct faces whose node list
    # includes it — a quad counts once, not once per triangle.
    face_value = _scatter_mean(face_of_triangle, column, len(per_face))
    has_value = np.zeros(len(per_face), dtype=bool)
    # A face is usable only if a finite value reached it; `[idx] = True` is an idempotent OR over the triangles.
    has_value[face_of_triangle[np.isfinite(column)]] = True
    usable = has_value & (per_face > 0)
    # `faces >= 0` drops the fill slots: a real `Mesh2d` normalises all connectivity padding (and only padding)
    # to negative in `Mesh2d.__init__`, so a non-negative entry is always a genuine node index.
    valid = (faces >= 0) & usable[:, None]
    face_index = np.broadcast_to(
        np.arange(len(per_face), dtype=np.intp)[:, None], faces.shape
    )
    return _scatter_mean(faces[valid], face_value[face_index[valid]], node_count)


def _mesh_surface(
    scene: Any,
    mesh: Any,
    node_z: Any,
    values: Any = None,
    location: str = "node",
    source_crs: Any = None,
    warp_by: Any = None,
    warp_factor: float = 1.0,
    warp_vector: Any = None,
) -> Any:
    """Build the PyVista ``PolyData`` surface a mesh layer draws, placed in the scene's display CRS.

    The connectivity is pyramids' (``Mesh2d.fan_triangles`` cuts every face into triangles with pure numpy);
    this warps the node coordinates into the scene's display CRS when the mesh declares a different one, lifts
    them to ``node_z``, and reads the triangles off them as the surface's cells. A triangle any of whose nodes
    warped to a non-finite coordinate — outside the projection's domain — is dropped, and the surviving nodes
    are re-indexed so the surface's bounds stay finite; that is how a partly off-view mesh still draws the part
    that is on it.

    Args:
        scene: The scene being drawn into. Its ``display_crs`` is adopted from the mesh when the scene has
            none yet **and the mesh places at least one face**, mirroring
            :meth:`~digitalearth.three_d.core.base.Scene3DBase._place` for a warpable input; a mesh that draws
            nothing leaves the scene's CRS untouched.
        mesh: A pyramids ``Mesh2d`` (``node_x`` / ``node_y`` / ``fan_triangles``, and an optional ``crs``).
        node_z: The elevation argument from :meth:`MeshMixin.trimesh`, resolved by :func:`_elevation`.
        values: The shading values to attach, or ``None`` for a flat surface — one per node (``location``
            ``"node"``, stored as ``point_data``) or one per fan-triangle (``"face"``, ``cell_data``), carried
            through the geometry's own drop/re-index of off-view faces. A wrong length is refused, naming both.
        location: ``"node"`` or ``"face"`` — which of the two ``values`` is aligned with.
        source_crs: The CRS ``mesh`` is in, used to reproject into the scene's display CRS; ``None`` falls back
            to ``mesh.crs`` (a ``MeshDataset`` carries its CRS on the wrapper, not the bare ``Mesh2d``).
        warp_by: A per-node scalar field (mesh order) to warp the built surface by along z with
            ``warp_by_scalar``, added on top of ``node_z``; subset to the drawn nodes. ``None`` applies none.
        warp_factor: The multiplier ``warp_by`` / ``warp_vector`` is scaled by before it displaces the surface.
        warp_vector: A per-node ``(node_count, 3)`` vector field to warp the surface by with ``warp_by_vector``
            (x/y/z displacement); subset to the drawn nodes. Wins over ``warp_by``. ``None`` applies none.

    Returns:
        A ``pyvista.PolyData`` surface whose cells are the mesh's fan triangles, or ``None`` when no triangle
        keeps all three nodes finite in the display CRS.
    """
    import numpy as np
    import pyvista as pv

    from digitalearth.base.spec.bounds import same_crs

    x = np.asarray(mesh.node_x, dtype="float64")
    y = np.asarray(mesh.node_y, dtype="float64")
    # The mesh's source CRS: a `MeshDataset` carries it on the wrapper, not on the bare `Mesh2d`, so the seam
    # conveys it as `source_crs`; a direct caller with a CRS-tagged `Mesh2d` falls back to `mesh.crs` (#557).
    held = source_crs if source_crs is not None else getattr(mesh, "crs", None)
    # Reproject only when the scene already draws in another CRS — this reads `display_crs`, it does not set
    # it. Adoption (setting the scene's CRS from this mesh) is deferred past the drawable check below, so a
    # mesh that places no face leaves the scene's CRS untouched (review L2).
    if (
        held is not None
        and scene.display_crs is not None
        and not same_crs(held, scene.display_crs)
    ):
        from pyramids.base.crs import reproject_coordinates

        xs, ys = reproject_coordinates(
            list(x), list(y), from_crs=held, to_crs=scene.display_crs
        )
        x, y = np.asarray(xs, dtype="float64"), np.asarray(ys, dtype="float64")
    z = _elevation(node_z, len(x))
    triangles = np.asarray(mesh.fan_triangles, dtype=np.intp)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    drawable = finite[triangles].all(axis=1)
    triangles = triangles[drawable]
    if len(triangles) == 0:
        return None
    # The mesh draws at least one face, so now adopt its CRS as the scene's when the scene has none yet —
    # the first drawn layer carrying a CRS sets it, exactly as `_place` does for a warpable input, but a
    # skipped mesh (returned above) never reaches here and so never sets it.
    if held is not None and scene.display_crs is None:
        scene.display_crs = held
    # Re-index to only the nodes the drawable triangles use, so a dropped (non-finite) node leaves no stray
    # point to stretch the surface's bounds. `searchsorted` maps each old index to its position in `used`.
    used = np.unique(triangles)
    remapped = np.searchsorted(used, triangles)
    points = np.column_stack([x[used], y[used], z[used]])
    # VTK face stream: each cell is `[n_points, *point_ids]`; every cell here is a triangle, so a leading 3.
    faces = np.hstack([np.full((len(remapped), 1), 3, dtype=np.intp), remapped]).ravel()
    surface = pv.PolyData(points, faces)
    if values is not None:
        from digitalearth.three_d.builders.vector import VALUE

        # Carry the shading values through the same drop/re-index as the geometry: a face value sits on each
        # drawn triangle (cell data), a node value on each kept node (point data), so a partly off-view mesh
        # keeps its colours aligned with the part that drew. `draw_trimesh` classifies them in place (#557).
        # `MeshMixin.trimesh` has already checked the length (so a wrong one raises before the scene is touched,
        # review L4): one value per fan-triangle for `"face"`, one per node for `"node"`. Carry it through the
        # same drop/re-index as the geometry — the drawable triangles for a face value, the kept nodes for a
        # node one — so a partly off-view mesh keeps its colours aligned with the part that drew.
        column = np.asarray(values, dtype="float64")
        if location == "face":
            surface.cell_data[VALUE] = column[drawable]
        else:
            surface.point_data[VALUE] = column[used]
    # Warp last, so it composes on top of the base z the geometry just set (PV5). The per-node fields take the
    # same `used` re-index as the geometry, so a partly off-view mesh warps the part that drew. `warp_by_scalar`
    # adds `scalar * factor` along z; `warp_by_vector` displaces each node by its 3-vector (x/y/z). A vector warp
    # wins over a scalar one when both are present. PyVista's warp returns a new surface carrying the data arrays.
    if warp_vector is not None:
        surface.point_data["_warp_vector"] = np.asarray(warp_vector, dtype="float64")[
            used
        ]
        surface = surface.warp_by_vector("_warp_vector", factor=warp_factor)
    elif warp_by is not None:
        surface.point_data["_warp_scalar"] = np.asarray(warp_by, dtype="float64")[used]
        surface = surface.warp_by_scalar("_warp_scalar", factor=warp_factor)
    return surface


def draw_trimesh(scene: Any, data: Any, layer: Any) -> Any:
    """Build the PyVista surface a described mesh layer asks for, and add it to the plotter.

    The 3-D drawer counterpart of :meth:`MeshMixin.trimesh`: it reads the flat-colour and relief keywords off
    the layer's description and the geometry off its source (the ``Mesh2d``), so the layer rebuilds from its
    description plus its source alone — which is what lets a stored figure draw the same surface again.

    Args:
        scene: The scene being drawn into.
        data: The layer's source — the ``Mesh2d`` the builder stored. The surface's connectivity and node
            coordinates come off it.
        layer: The layer's description, whose props carry the shading keywords (``values``, ``location``,
            ``cmap``, ``scheme``, ``k``) and ``source_crs`` as well as ``node_z``, ``color``, ``opacity``,
            ``show_edges``
            and ``edge_color``.

    Returns:
        The ``(surface, actor)`` pair, or ``None`` when the mesh placed no drawable face and the scene is not
        ``strict``.
    """
    from digitalearth.three_d.builders.vector import VALUE
    from digitalearth.three_d.core.base import classified_scalars

    props = drawing_props(layer.symbology.props)
    node_z = props.pop("node_z", None)
    warp_by = props.pop("warp_by", None)
    warp_factor = props.pop("warp_factor", 1.0)
    warp_vector = props.pop("warp_vector", None)
    values = props.pop("values", None)
    location = props.pop("location", "node")
    cmap = props.pop("cmap", "viridis")
    scheme = props.pop("scheme", None)
    k = props.pop("k", 5)
    source_crs = props.pop("source_crs", None)
    color = props.pop("color", MESH_FILL_COLOR)
    opacity = props.pop("opacity", None)
    show_edges = props.pop("show_edges", True)
    edge_color = props.pop("edge_color", MESH_EDGE_COLOR)
    surface = _mesh_surface(
        scene,
        data,
        node_z,
        values,
        location,
        source_crs,
        warp_by=warp_by,
        warp_factor=warp_factor,
        warp_vector=warp_vector,
    )
    if surface is None:
        scene._skip_empty(
            "trimesh",
            "no triangle of the mesh keeps all three nodes finite in the display CRS, so there is nothing "
            "to draw",
        )
        return None
    extra: dict[str, Any] = {"show_edges": bool(show_edges), "edge_color": edge_color}
    if opacity is not None:
        extra["opacity"] = opacity
    if values is None:
        actor = scene.plotter.add_mesh(surface, color=color, **extra, **props)
        return surface, actor
    # Shaded by the mesh's own variable (#557): `_mesh_surface` carried the raw values through the geometry's
    # drop/re-index; classify them into the scalars PyVista colours by — the same classification every tier
    # cuts its classes with — and draw the surface unlit so the colour reads flat on a strict GL (a lit
    # normal-less surface came back blank on Mesa 26 llvmpipe, #538), the 3-D sibling of static `tripcolor`.
    reserved = {"scalars", "lighting"} & props.keys()
    if reserved:
        raise TypeError(
            f"{', '.join(sorted(reserved))} are set by the shaded path and cannot be passed to a value-shaded "
            f"trimesh; shade with values=/cmap= and drop them"
        )
    store = surface.cell_data if location == "face" else surface.point_data
    encoding = layer.symbology.encoding("color")
    style = classified_scalars(
        store[VALUE],
        scheme=scheme,
        k=k,
        cmap=cmap,
        scale=None if encoding is None else encoding.scale,
    )
    store[VALUE] = style.pop("scalars")
    actor = scene.plotter.add_mesh(
        surface, scalars=VALUE, lighting=False, **style, **extra, **props
    )
    return surface, actor


def _import_model(plotter: Any, path: str) -> tuple[list[Any], Any]:
    """Read a model onto a plotter with the reader for its file ending.

    Args:
        plotter: The plotter.
        path: The model's file. A `.gltf` or `.glb` keeps its materials; OBJ, VRML and 3DS have readers of their own, and
            FBX, COLLADA and 3MF share one.

    Returns:
        The model's actors, and the reader of a glTF model, which can move its parts (`None` for the others).

    Raises:
        FileNotFoundError: when a glTF, FBX, COLLADA or 3MF file is not there.
        ImportError: when the file needs the `models` extra and it is not installed.
        ValueError: when an FBX, COLLADA or 3MF file cannot be read.
    """
    import os

    if os.path.splitext(path)[1].lower() in MODEL_FILES:
        return read_model(path), None
    before = {id(actor) for actor in plotter.renderer.actors.values()}
    name = _MODEL_IMPORTERS.get(os.path.splitext(path)[1].lower(), "import_gltf")
    importer = None
    if name == "import_gltf":
        # PyVista's own import throws away the reader, which is what can move the parts of an animated model.
        from vtkmodules.vtkIOImport import vtkGLTFImporter

        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        importer = vtkGLTFImporter()
        importer.SetFileName(path)
        importer.SetRenderWindow(plotter.render_window)
        importer.Update()
    else:
        getattr(plotter, name)(path)
    actors = plotter.renderer.actors.values()
    return [actor for actor in actors if id(actor) not in before], importer


def draw_gltf(scene: Any, _data: Any, layer: Any) -> Any:
    """Import a textured glTF / GLB model onto the plotter as one grouped layer (CM-8).

    The drawer counterpart of :meth:`MeshMixin.import_gltf`. It reads the model's path off the layer's
    description (recorded as a plain ``path`` prop — a glTF model draws from no figure source, the same way a
    UGRID ``trimesh`` draws from its recorded rings) and imports it with :meth:`pyvista.Plotter.import_gltf`,
    which keeps the materials and textures :func:`pyvista.read` drops. The importer adds one actor per surface
    straight to the renderer; this collects those and groups them under a single ``vtkAssembly`` added as the
    layer's one actor, so the renderer tracks, hides and removes the whole model through one handle — and
    redraws it from the path on a grid or a bundle reload like every other described layer. ``set_camera=False``
    keeps the scene's own camera rather than the one baked into the glTF.

    Args:
        scene: The scene being drawn into.
        _data: Unused — a glTF model has no feature source in the figure; its path is on the layer.
        layer: The layer's description, whose props carry the model's ``path``.

    Returns:
        The ``(assembly, actor)`` pair, or ``None`` when the model imported no surface and the scene is not
        ``strict``.
    """
    import os

    import vtk

    props = drawing_props(layer.symbology.props)
    path, transform = props["path"], props.get("transform")
    plotter = scene.plotter
    if os.path.splitext(path)[1].lower() in _MESH_READERS:
        # STL/PLY carry one mesh and no scene graph, so there is nothing to group: read the mesh with
        # pyvista.read and add it as the layer's single actor (PX3).
        import pyvista as pv

        mesh = pv.read(path)
        if isinstance(mesh, pv.MultiBlock):
            mesh = mesh.combine()
        if mesh.n_points == 0:
            scene._skip_empty(
                "gltf",
                f"the mesh at {path!r} has no points, so there is nothing to draw",
            )
            return None
        actor = plotter.add_mesh(mesh)
        if transform is not None:
            put_model(actor, transform)
        return mesh, actor
    renderer = plotter.renderer
    imported, importer = _import_model(plotter, path)
    if not imported:
        scene._skip_empty(
            "gltf",
            f"the model at {path!r} imported no drawable surface, so there is nothing to draw",
        )
        return None
    # The importer added each surface as its own loose actor; group them under one assembly and take the loose
    # ones back off, so the layer is a single handle the renderer can hide and remove as a unit — and the
    # per-surface materials/textures ride along, because each part keeps its own mapper and property.
    assembly = vtk.vtkAssembly()
    for actor in imported:
        assembly.AddPart(actor)
        renderer.RemoveActor(actor)
    if transform is not None:
        put_model(assembly, transform)
    if importer is not None:
        scene._model_importers[layer.id] = importer
        if props.get("pose") is not None:
            _pose(importer, props["pose"])
    added = plotter.add_actor(assembly, render=False)
    actor = added[0] if isinstance(added, tuple) else added
    return assembly, actor
