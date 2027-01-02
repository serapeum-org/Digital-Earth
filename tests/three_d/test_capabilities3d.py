"""What the 3-D tier declares, held against what it actually draws (U-1, #294).

`tests/three_d/test_seam3d.py::TestTheDeclaration` already covers the row's identity: whose it is, that it is
a :class:`~digitalearth.base.capabilities.Capabilities`, that it loads without PyVista, that `api.py` derives
its row from it, and that a `quickmap` refusal carries its reason. What it does not cover is whether the row
is *true* — and a declaration that claims something nothing implements is worse than no declaration
(`planning/refactor/backends/api-unification.md` §2, "`hasattr` capability lies").

These are the three claims, each read off what the tier does rather than off a second table beside it:

* **every declared kind has a builder that records it** — the builder is called, and the kind it writes into
  the figure is what is compared. `test_seam3d.py` checks that every declared kind resolves to a *drawer*;
  a drawer with no builder to feed it is still a kind no caller can ask for by name.
* **every declared channel reaches the layer** — this tier folds no `Encoding`: a channel arrives as a
  keyword and is stored in `Symbology.props` for the drawer to hand PyVista, so that is where it is read
  back from. The `data_driven` pair are read back as a column or an array reference instead of a constant.
* **the schemes are the shared classifier's**, which is contract C4.
"""

import re

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

import geopandas as gpd  # noqa: E402
from shapely.geometry import LineString, Polygon  # noqa: E402

from digitalearth.base.spec import Scale  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402
from digitalearth.three_d.builders.point_cloud import SCALAR  # noqa: E402
from digitalearth.three_d.capabilities import CAPABILITIES  # noqa: E402
from digitalearth.three_d.render.renderer import DRAWN_KINDS, drawer_for  # noqa: E402
from tests.three_d._ugrid_helpers import bare_ugrid_mesh  # noqa: E402

#: The committed raster the surface builders are given. Read from the repo root, as the rest of the suite does.
DEM_PATH = "examples/data/acc4000.tif"

#: A tiny glTF model, written once and reused — so the `gltf` builder has something to import with no network
#: call and no committed binary fixture.
_GLTF_CACHE: list[str] = []


def _gltf_model() -> str:
    """Return the path to a tiny two-surface glTF model, written once per session.

    Two coloured boxes exported through PyVista's own glTF writer — enough for `import_gltf` to import a
    materialised model, the same export/import round trip a real `pyramids-citymodels` `to_gltf` would feed.

    Returns:
        The path to the ``.gltf`` file.
    """
    if not _GLTF_CACHE:
        import tempfile
        from pathlib import Path

        writer = pv.Plotter(off_screen=True)
        writer.add_mesh(pv.Box(bounds=(0, 1, 0, 1, 0, 1)).triangulate(), color="tan")
        writer.add_mesh(
            pv.Box(bounds=(0, 1, 0, 1, 1, 2)).triangulate(), color="firebrick"
        )
        path = Path(tempfile.mkdtemp()) / "model.gltf"
        writer.export_gltf(str(path))
        writer.close()
        _GLTF_CACHE.append(str(path))
    return _GLTF_CACHE[0]


def _cloud() -> np.ndarray:
    """Return three xyz points.

    Returns:
        The array every point-cloud call below is given.
    """
    return np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 0.5, 0.2]])


def _four_points() -> np.ndarray:
    """Return four xyz points, one per value the classification check colours.

    Returns:
        The array the classified point-cloud call is given.
    """
    return np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 0.5, 0.2], [3.0, 1.5, 0.4]]
    )


def _cube() -> np.ndarray:
    """Return a small 3-D scalar field.

    Returns:
        The array `volume` and `isosurface` are given.
    """
    return np.random.default_rng(3).random((6, 6, 6))


def _polygons() -> gpd.GeoDataFrame:
    """Return two polygons with a numeric column and a height column.

    Returns:
        The collection `extruded_polygons` is given.
    """
    return gpd.GeoDataFrame(
        {"value": [1.0, 2.0], "storeys": [10.0, 20.0]},
        geometry=[
            Polygon([(4.0, 52.0), (5.0, 52.0), (5.0, 53.0), (4.0, 53.0)]),
            Polygon([(5.0, 52.0), (6.0, 52.0), (6.0, 53.0), (5.0, 53.0)]),
        ],
        crs=4326,
    )


def _lines() -> gpd.GeoDataFrame:
    """Return two line features with a numeric column.

    Returns:
        The collection `lines` is given.
    """
    return gpd.GeoDataFrame(
        {"value": [1.0, 2.0]},
        geometry=[
            LineString([(4.0, 52.0), (5.0, 52.5), (6.0, 52.0)]),
            LineString([(4.0, 53.0), (6.0, 53.0)]),
        ],
        crs=4326,
    )


def _flow_field() -> np.ndarray:
    """Return a small rotational ``(nz, ny, nx, 3)`` vector field.

    Returns:
        The field a `streamlines` layer is built from.
    """
    ax = np.linspace(-1.0, 1.0, 8)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    return np.stack([-y, x, np.zeros_like(z)], axis=-1)


def _dem():
    """Return the committed raster.

    Returns:
        A pyramids `Dataset`.
    """
    from pyramids.dataset import Dataset

    return Dataset.read_file(DEM_PATH)


def _mesh():
    """Return a two-face UGRID mesh (a quad and a triangle) for the ``trimesh`` builder.

    Returns:
        A pyramids `Mesh2d` — the same shape the shared ``ugrid_mesh`` fixture builds, so the three fan
        triangles the quad and triangle cut into are the mesh's own faces.
    """
    return bare_ugrid_mesh()


def _add_basemap(scene):
    """Record a `basemap` layer without touching the network.

    `basemap`'s drawer fetches web-map tiles over HTTP, which a test must not do, so the headless seam
    `fetch_basemap_image` is replaced with one returning a synthetic RGBA image and a Web-Mercator extent for
    the duration of the call, then restored.

    Args:
        scene: The scene to draw the basemap on.

    Returns:
        The registered actor.
    """
    import digitalearth.three_d.decoration.decoration as deco

    original = deco.fetch_basemap_image
    deco.fetch_basemap_image = lambda bbox, provider, zoom: (
        np.full((4, 4, 4), 128, dtype="uint8"),
        (-1_000_000.0, 4_000_000.0, 3_000_000.0, 8_000_000.0),
    )
    try:
        return scene.basemap(bbox=(-10.0, 35.0, 30.0, 60.0), zoom=3)
    finally:
        deco.fetch_basemap_image = original


#: Declared kind -> the builder call that records it. Every kind the row claims is here, so a kind added to
#: the declaration without a builder has no entry and is caught by the coverage check below — and a builder
#: that stops recording its kind fails on the call rather than on a list.
#:
#: `globe` is the only one that records two: it draws the raster onto the sphere and puts the shoreline on it
#: in the same call, which is why the tier declares a `coastlines` kind while having no standalone coastline
#: builder (review M6 on #295). `basemap` draws from the network, so `_add_basemap` stubs its fetch seam.
def _building_surfaces() -> gpd.GeoDataFrame:
    """Return a few 3-D (Polygon Z) building surfaces — a wall and a roof slope.

    Returns:
        The collection `buildings` is given.
    """
    return gpd.GeoDataFrame(
        geometry=[
            Polygon([(0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3)]),
            Polygon([(0, 0, 3), (4, 0, 3), (2, 0, 5)]),
        ]
    )


BUILDERS = {
    "terrain": lambda scene: scene.terrain(_dem()),
    "point_cloud": lambda scene: scene.point_cloud(_cloud()),
    "points": lambda scene: scene.points(_cloud()),
    "polygons": lambda scene: scene.polygons(_polygons()),
    "choropleth": lambda scene: scene.choropleth(_polygons(), column="value"),
    "mesh": lambda scene: scene.trimesh(_mesh()),
    "volume": lambda scene: scene.volume(_cube()),
    "isosurface": lambda scene: scene.isosurface(_cube(), isosurfaces=[0.5]),
    "cross_section": lambda scene: scene.cross_section(
        _cube(), [[0.0, 5.0], [11.0, 5.0]]
    ),
    "contours": lambda scene: scene.contours(_dem()),
    "flow_texture": lambda scene: scene.flow_texture(np.ones((5, 5)), np.ones((5, 5))),
    "blocks": lambda scene: scene.blocks(np.arange(8).reshape(2, 2, 2)),
    "slices": lambda scene: scene.slices(_cube()),
    "trajectories": lambda scene: scene.trajectories(_lines()),
    "trips": lambda scene: scene.trips(
        _lines().assign(t=[list(range(len(g.coords))) for g in _lines().geometry]),
        timestamps="t",
    ),
    "columns": lambda scene: scene.columns(_polygons(), height="value", radius=0.1),
    "tensors": lambda scene: scene.tensors(np.zeros((1, 3)), [np.eye(3)]),
    "curtain": lambda scene: scene.curtain([(0, 0), (9, 0)], _cube()[0], top=5),
    "vectors": lambda scene: scene.vectors(np.zeros((2, 3)), np.ones((2, 3))),
    "extrusion": lambda scene: scene.extruded_polygons(_polygons(), height=10.0),
    "buildings": lambda scene: scene.buildings(_building_surfaces()),
    "gltf": lambda scene: scene.import_gltf(_gltf_model()),
    "lines": lambda scene: scene.lines(_lines()),
    "streamlines": lambda scene: scene.streamlines(_flow_field(), n_points=30),
    "gaussian_splats": lambda scene: scene.gaussian_splats(np.zeros((1, 3)), 1.0),
    "boreholes": lambda scene: scene.boreholes(
        _polygons().assign(top=5.0, bottom=1.0), column="value"
    ),
    "vector_slices": lambda scene: scene.vector_slices(_flow_field()),
    "raster": lambda scene: scene.globe(_dem()),
    "coastlines": lambda scene: scene.globe(_dem()),
    "geodesic_line": lambda scene: scene.geodesic_line([0.0, 40.0], [0.0, 40.0]),
    "globe_points": lambda scene: scene.globe_points([0.0, 40.0], [0.0, 40.0]),
    "globe_mesh": lambda scene: scene.globe_curvilinear(
        np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    ),
    # A ready pv.Texture (not a name) keeps this offline — no geovista-data download in the meta-test.
    "globe_base": lambda scene: scene.globe(
        _dem(),
        imagery=pv.Texture(np.zeros((2, 2, 3), dtype=np.uint8)),
        coastlines=False,
    ),
    "reference_lines": lambda scene: scene.coastlines(),
    "reference_fill": lambda scene: scene.ocean(),
    "text": lambda scene: scene.text(0.0, 0.0, "here"),
    "basemap": _add_basemap,
    "graticule": lambda scene: scene.graticule(bbox=(-10.0, 35.0, 30.0, 60.0)),
    "labels": lambda scene: scene.labels(_polygons(), column="value"),
    "bivariate": lambda scene: scene.bivariate(
        np.add.outer(np.arange(6.0), np.arange(6.0)),
        np.add.outer(np.arange(6.0)[::-1], np.arange(6.0)),
    ),
    "custom:pyvista": lambda scene: scene.add_mesh(pv.Sphere()),
}


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        The scene under test.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


def _props(scene, build) -> dict:
    """Return the properties the last layer a builder call records carries.

    Args:
        scene: The scene to build on.
        build: A callable taking the scene and calling one builder on it.

    Returns:
        The last layer's `Symbology.props`, which is where this tier keeps the engine keywords a channel
        arrived as.
    """
    build(scene)
    return dict(scene.figure_spec.layers.get(scene.layer_ids[-1]).symbology.props)


class TestEveryDeclaredKindIsBuilt:
    """A drawer is half the answer; a builder that records the kind is the other half."""

    def test_every_declared_kind_has_a_builder_here(self):
        """The table above has to name every declared kind, or a claim goes unexercised."""
        difference = sorted(set(BUILDERS).symmetric_difference(CAPABILITIES.kinds))
        assert difference == [], (
            f"{difference} are declared with no builder call, or called without being declared"
        )

    def test_the_declaration_and_the_drawer_table_are_the_same_list(self):
        """This tier draws everything it declares from a description, so the two lists are one.

        Test scenario:
            The interactive tier's `custom:holoviews` is the counter-example — declared and deliberately not
            in `DRAWN_KINDS`, because a caller's own element has no description to rebuild it from. Here a
            caller's own mesh *is* redrawn from its description, so nothing is outside the drawer table, and
            asserting the stronger form is what makes a kind that quietly drops out of one list fail.
        """
        difference = sorted(CAPABILITIES.kinds.symmetric_difference(DRAWN_KINDS))
        assert difference == [], f"{difference} is in one list and not the other"

    @pytest.mark.parametrize("kind", sorted(BUILDERS))
    def test_a_builder_records_the_declared_kind(self, scene, kind):
        """Calling the builder leaves a layer of that kind in the figure.

        Args:
            scene: The scene under test.
            kind: The declared kind being built.
        """
        BUILDERS[kind](scene)
        recorded = [scene.figure_spec.layers.get(name).kind for name in scene.layer_ids]
        assert kind in recorded, f"{kind} was declared but {recorded} was recorded"


class TestEveryDeclaredChannelReachesTheLayer:
    """This tier folds no encoding, so a channel has to arrive as a property the drawer can read."""

    #: Channel -> (the builder call that sets it, the property it lands under, the value asked for).
    CARRIED = {
        "color": (
            lambda scene: scene.point_cloud(_cloud(), cmap="magma"),
            "cmap",
            "magma",
        ),
        "opacity": (
            lambda scene: scene.point_cloud(_cloud(), opacity=0.4),
            "opacity",
            0.4,
        ),
        "size": (lambda scene: scene.point_cloud(_cloud(), size=9.0), "size", 9.0),
        "height": (
            lambda scene: scene.extruded_polygons(_polygons(), height=42.0),
            "height",
            42.0,
        ),
    }

    def test_every_declared_channel_is_covered_here(self):
        """The table has to name every channel the row claims."""
        difference = sorted(
            set(self.CARRIED).symmetric_difference(CAPABILITIES.channels)
        )
        assert difference == [], (
            f"{difference} are declared and unchecked, or checked and undeclared"
        )

    @pytest.mark.parametrize("channel", sorted(CARRIED))
    def test_a_channel_set_from_a_keyword_reaches_the_recorded_properties(
        self, scene, channel
    ):
        """What the caller asked for is what the layer records for the drawer to hand PyVista.

        Args:
            scene: The scene under test.
            channel: The declared channel under test.
        """
        build, key, asked = self.CARRIED[channel]
        assert _props(scene, build)[key] == asked, (channel, key)


class TestOnlyTheDataDrivenChannelsTakeAField:
    """`data_driven` is the narrower claim: which channels a *column* can drive, not just a constant."""

    def test_a_data_driven_colour_takes_a_column(self, scene):
        """`column=` colours each prism by its own value rather than by one chosen colour."""
        recorded = _props(
            scene,
            lambda built: built.extruded_polygons(
                _polygons(), column="value", scheme="quantiles", k=2
            ),
        )
        assert recorded["column"] == "value", recorded

    def test_a_data_driven_colour_takes_an_array_of_values(self, scene):
        """The other spelling: a point cloud is coloured by an array as long as the cloud.

        Test scenario:
            The array is held by reference rather than written into the description — a cloud's values are
            hundreds of thousands of numbers — so what is recorded is a reference, and the check is that the
            slot was filled at all rather than left at `None`.
        """
        recorded = _props(
            scene,
            lambda built: built.point_cloud(_cloud(), values=np.array([1.0, 2.0, 3.0])),
        )
        assert recorded["values"] is not None, recorded

    def test_a_data_driven_height_takes_a_column(self, scene):
        """`height="storeys"` extrudes each polygon by its own value."""
        recorded = _props(
            scene, lambda built: built.extruded_polygons(_polygons(), height="storeys")
        )
        assert recorded["height"] == "storeys", recorded

    @pytest.mark.parametrize(
        ("channel", "key", "asked"),
        [("opacity", "opacity", 0.4), ("size", "size", 9.0)],
    )
    def test_a_channel_outside_data_driven_records_a_constant(
        self, scene, channel, key, asked
    ):
        """The narrower claim has to be narrower: these two take a number and nothing else.

        Args:
            scene: The scene under test.
            channel: The declared channel under test.
            key: The property it lands under.
            asked: The constant the builder was given.

        Test scenario:
            A channel a column could drive would record the column's name here. Declaring one of these as
            `data_driven` without giving its builder a `column=` is the lie this catches.
        """
        assert channel not in CAPABILITIES.data_driven, sorted(CAPABILITIES.data_driven)
        recorded = _props(
            scene, lambda built: built.point_cloud(_cloud(), **{channel: asked})
        )
        assert recorded[key] == asked, (channel, recorded)


class TestTheSchemesAreTheSharedClassifiers:
    """Contract C4 — one `scheme`/`k` pair cuts the same classes here as on every other tier."""

    @pytest.mark.parametrize("scheme", sorted(CAPABILITIES.schemes - {"categorical"}))
    def test_every_declared_scheme_cuts_classes(self, scheme):
        """A scheme the shared classifier does not know would be a name nothing accepts.

        Args:
            scheme: The declared scheme under test.
        """
        assert len(Scale.breaks_of(list(range(100)), scheme, 3)) >= 2, scheme

    def test_the_nominal_scheme_is_declared(self):
        """`categorical` is not a classifier scheme; it is the nominal path, and C4 pins its meaning."""
        assert "categorical" in CAPABILITIES.schemes, sorted(CAPABILITIES.schemes)

    def test_a_classified_layer_cuts_the_number_of_classes_it_was_asked_for(
        self, scene
    ):
        """C4's own shape: `scheme` + `k` reach the classifier rather than being swallowed.

        Args:
            scene: The scene under test.

        Test scenario:
            Reading `scheme` and `k` back off the description asked nothing: they are the keywords the call
            had just passed, so the check passed with the classifier itself stubbed out (review L7). What is
            read now is what was **drawn** — VTK has no class breaks, so a classified layer reaches the
            engine as per-point class *indices* — against the classes the shared classifier's own edges put
            those values in. The four values are chosen so that the schemes disagree: quantiles split them
            at the median, an equal-interval cut of the same `k` would not.
        """
        values = np.array([1.0, 2.0, 3.0, 40.0])
        scene.point_cloud(_four_points(), values=values, scheme="quantiles", k=2)
        drawn = [int(value) for value in scene.mesh_of(scene.layer_ids[-1])[SCALAR]]
        # The class each value falls in according to the shared classifier's edges, computed here rather
        # than taken from the tier: `breaks_of` is what C4 says every tier cuts with.
        interior = list(Scale.breaks_of(values.tolist(), "quantiles", 2))[1:-1]
        expected = [
            int(np.searchsorted(interior, value, side="right")) for value in values
        ]
        assert drawn == expected, (drawn, expected, interior)


class TestARefusalCarriesTheDeclaredReason:
    """A kind another tier's figure names is refused by name; one the tier now draws is not refused at all."""

    def test_basemap_is_now_drawn_not_refused(self):
        """`basemap` used to be this tier's one absent kind; the #294 follow-up built it, so it resolves.

        Test scenario:
            The 3-D basemap (web-map tiles draped on the ground plane) moved `basemap` from `absent` into
            `kinds`, so the refusal that once carried "no map tiles to drape" is gone — the request is no
            longer refused, and `drawer_for` returns its drawer like any other drawn kind. The tier now
            declares no layer kind absent at all; the reason-carrying path is exercised by the kinds other
            tiers still decline (and by `tests/base/test_capabilities.py`).
        """
        assert "basemap" not in CAPABILITIES.absent, CAPABILITIES.absent
        assert drawer_for("basemap") is not None

    def test_a_kind_the_tier_never_spoke_about_gets_no_invented_reason(self):
        """The other half: no declared reason, no sentence written at the call site.

        Test scenario:
            The tier says nothing about `hexbin` — it is simply another tier's kind — so the refusal names it
            and lists what this tier draws, and stops there. If the clause were unconditional it would be the
            hand-written sentence #294 exists to remove, wearing the declaration's clothes. (`choropleth` used
            to be the example here; it is a drawn 3-D kind now that the flat builders landed, so a kind the
            tier still does not draw stands in.)
        """
        assert CAPABILITIES.reason("hexbin") is None, CAPABILITIES.absent
        with pytest.raises(KeyError) as refused:
            drawer_for("hexbin")
        assert "—" not in str(refused.value), str(refused.value)

    def test_a_name_the_tier_decided_against_is_refused_with_its_reason(self):
        """What the declaration says of a name is in the refusal, under this tier's own name.

        Test scenario:
            `time_slider` is a feature this tier declares absent with a reason. No drawer has that name either.
        """
        with pytest.raises(KeyError) as refused:
            drawer_for("time_slider")
        message = refused.value.args[0]
        opening = "the 3-D tier does not draw 'time_slider' layers — "
        assert message.startswith(opening + CAPABILITIES.reason("time_slider")), message


class TestNoMessageNamesAMethodTheTierLost:
    """M3 (the 3-D half) — a refusal or a cross-reference may only name a method that exists.

    `Scene3D.animate` was one of the eighteen deprecated spellings this branch deleted; the live name is
    `record`. The `time_slider` refusal still told a caller to use `animate()`, and four `:meth:` references
    pointed at it as well. A message naming a method the tier no longer has is worse than no message: it
    sends the reader to a `TypeError`.

    Matched on the **receiver**, not the name: `terrain`, `globe` and `animate` were also *web*-tier aliases,
    and `Scene3D.terrain`/`Scene3D.globe` are current methods that merely share a spelling with one.
    """

    #: A bare cross-reference — `` :meth:`orbit` `` — as opposed to a dotted one naming another package's
    #: class, which resolves elsewhere and is not this tier's to keep true.
    BARE_REFERENCE = re.compile(r":meth:`~?([A-Za-z_][A-Za-z0-9_]*)`")

    #: A method-shaped token in a sentence: the `animate()` a refusal tells the caller to write.
    CALLABLE_TOKEN = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\(\)")

    @staticmethod
    def _live_names() -> set:
        """Every attribute name the tier's own classes answer to.

        Returns:
            The union over every class defined in `digitalearth.three_d`, so a reference to a renderer
            method (`is_visible`) is as live as one to a scene method (`orbit`) — both are names a reader can
            look up in this package.
        """
        import importlib
        import inspect
        import pkgutil

        import digitalearth.three_d as tier

        live: set = set()
        # walk_packages, not iter_modules: the tier's classes now live in per-concern subpackages
        # (render/, builders/, …), so recurse rather than reading only the top-level modules.
        for info in pkgutil.walk_packages(tier.__path__, prefix=f"{tier.__name__}."):
            module = importlib.import_module(info.name)
            for _, held in inspect.getmembers(module, inspect.isclass):
                if held.__module__.startswith(tier.__name__):
                    live |= set(dir(held))
        return live

    @staticmethod
    def _tier_sources():
        """The tier's modules, as `(path, text)` pairs.

        Returns:
            Every ``.py`` file under ``src/digitalearth/three_d``, at any depth, read as text. ``rglob`` rather
            than ``glob``: the tier is flat today, so the two read the same files, but a subpackage added to it
            would otherwise leave this guard reading past it silently — which is the single-tree blindness
            `tests/base/test_live_method_references.py` was added for (review R2-M6). That module is the
            package-wide half of this check, resolving a reference on the **class** it names; this one stays,
            because resolving a bare name against *this tier's* classes is stricter than against every class
            in the package.
        """
        import pathlib

        root = (
            pathlib.Path(__file__).resolve().parents[2]
            / "src"
            / "digitalearth"
            / "three_d"
        )
        return [
            (path, path.read_text(encoding="utf-8"))
            for path in sorted(root.rglob("*.py"))
        ]

    def test_no_bare_cross_reference_points_at_a_deleted_method(self):
        """Every `` :meth:`name` `` in the tier resolves on one of the tier's own classes.

        Test scenario:
            A dangling `:meth:` renders as plain text in the built docs, so nothing fails — mkdocs is not
            nitpicky about a target it cannot find. The reference is checked against the code instead.
        """
        live = self._live_names()
        dangling = []
        for path, text in self._tier_sources():
            for number, line in enumerate(text.splitlines(), start=1):
                for name in self.BARE_REFERENCE.findall(line):
                    if name not in live:
                        dangling.append(f"{path.name}:{number}: :meth:`{name}`")
        assert dangling == [], (
            f"these cross-references name a method no class in the tier has: {dangling}"
        )

    def test_no_capability_refusal_tells_the_caller_to_call_a_deleted_method(self):
        """A reason that names `foo()` must name a method `Scene3D` really has.

        Test scenario:
            These strings are user-facing: `resolved_controls` and `CAPABILITIES.require` quote them back in
            the exception a caller sees, so a stale name here is advice that raises when followed.
        """
        from digitalearth.three_d import Scene3D
        from digitalearth.three_d.capabilities import CAPABILITIES

        wrong = {}
        for feature, reason in CAPABILITIES.absent.items():
            named = [
                token
                for token in self.CALLABLE_TOKEN.findall(reason)
                if not hasattr(Scene3D, token)
            ]
            if named:
                wrong[feature] = named
        assert wrong == {}, (
            f"these refusals tell a caller to use a method Scene3D does not have: {wrong}"
        )
