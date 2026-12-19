"""Cross-section of a 3-D volume along a transect line (GRP-2: PV7).

``Scene3D.cross_section(volume, line)`` is a new drawn kind: it slices a 3-D field along a transect (PyVista's
``DataSet.slice_along_line``), producing a vertical "curtain" cross-section as its own layer. The transect is
given as coordinates or as a pyramids ``FeatureCollection`` line (whose CRS is reprojected into the scene's
display CRS). Headless; needs the ``3d`` extra.
"""

# ruff: noqa: E402
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.three_d import Scene3D
from digitalearth.three_d.builders.volume import FIELD


def _cube():
    """Return a 12x12x12 Gaussian blob cube, identity-placed (grid coords 0..11 per axis).

    Returns:
        A 3-D ``numpy`` field a volume/cross-section can be built from.
    """
    ax = np.linspace(-2.0, 2.0, 12)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    return np.exp(-(xx**2 + yy**2 + zz**2))


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to slice volumes in.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestCrossSection:
    """``cross_section`` slices a volume along a line into a new layer."""

    def test_cross_section_is_a_vertical_curtain_layer(self, scene):
        """Slicing a volume along a transect adds a ``cross_section`` layer spanning the volume's z (PV7).

        Args:
            scene: The scene under test.

        Test scenario:
            A transect across the identity-placed cube (x 0..11 at y=5) produces a non-empty cross-section of
            the new ``cross_section`` kind whose z-extent is positive — the vertical curtain, not a flat line.
        """
        scene.cross_section(_cube(), [[0.0, 5.0], [11.0, 5.0]], name="xs")
        assert "xs" in scene.layer_ids, list(scene.layer_ids)
        assert scene.get_layer("xs").kind == "cross_section", scene.get_layer("xs").kind
        poly = scene.renderer.drawn["xs"][0]
        assert poly.n_points > 0, poly.n_points
        assert poly.bounds[5] - poly.bounds[4] > 0, poly.bounds

    def test_the_slice_carries_the_volume_field(self, scene):
        """The cross-section keeps the volume's scalar field, so it can be coloured by it (PV7).

        Args:
            scene: The scene under test.
        """
        scene.cross_section(_cube(), [[0.0, 5.0], [11.0, 5.0]], name="xs")
        poly = scene.renderer.drawn["xs"][0]
        assert FIELD in poly.point_data, list(poly.point_data.keys())

    def test_a_feature_collection_line_is_accepted(
        self, scene, make_feature_collection
    ):
        """A pyramids ``FeatureCollection`` line is accepted as the transect, not only raw coordinates (PV7).

        Args:
            scene: The scene under test.
            make_feature_collection: Factory building an EPSG:4326 ``FeatureCollection``.

        Test scenario:
            A single-line collection is sliced the same way a coordinate list is, so the transect can come
            straight from pyramids vector data.
        """
        from shapely.geometry import LineString

        fc = make_feature_collection([LineString([(0.0, 5.0), (11.0, 5.0)])])
        scene.cross_section(_cube(), fc, name="xs")
        assert scene.get_layer("xs").kind == "cross_section", scene.get_layer("xs").kind
        assert scene.renderer.drawn["xs"][0].n_points > 0

    def test_coordinates_fewer_than_two_points_are_refused(self, scene):
        """A transect given as coordinates must be at least two points, else it is refused (PV7).

        Args:
            scene: The scene under test.
        """
        cube = _cube()
        with pytest.raises(ValueError, match="cross_section line"):
            scene.cross_section(cube, [[0.0, 5.0]])

    def test_a_feature_collection_with_too_few_points_is_refused(
        self, scene, make_feature_collection
    ):
        """A ``FeatureCollection`` transect is held to the same >=2-points rule as raw coordinates (PV7, L2).

        Args:
            scene: The scene under test.
            make_feature_collection: Factory building an EPSG:4326 ``FeatureCollection``.

        Test scenario:
            A degenerate single-point geometry (a ``Point``) is refused with the same ``cross_section line``
            error the coordinate path raises — the validation is applied after the coordinates are extracted,
            so both input shapes are checked.
        """
        from shapely.geometry import Point

        cube = _cube()
        fc = make_feature_collection([Point(0.0, 5.0)])
        with pytest.raises(ValueError, match="cross_section line"):
            scene.cross_section(cube, fc)

    def test_a_transect_in_another_crs_is_reprojected(self, scene):
        """A transect whose CRS differs from the scene's display CRS is reprojected through pyramids (PV7).

        Args:
            scene: The scene under test.

        Test scenario:
            With the scene in EPSG:3857 and the transect given in EPSG:4326, the lon/lat points are reprojected
            to metres before the slice is cut. Those metres land far outside the identity-placed cube, so the
            slice is empty and the layer is skipped — which both drives the reprojection path and the
            empty-slice guard.
        """
        scene.display_crs = "EPSG:3857"
        scene.cross_section(
            _cube(), [[0.0, 5.0], [11.0, 5.0]], line_crs="EPSG:4326", name="xs"
        )
        assert "xs" not in scene.renderer.drawn, list(scene.renderer.drawn)

    def test_the_transect_is_recorded_on_the_layer(self, scene):
        """The transect is stored on the layer's description, so the cross-section redraws from it (PV7).

        Args:
            scene: The scene under test.

        Test scenario:
            The layer's props carry the sampled transect (``line``) and its ``resolution`` — the config a grid
            or bundle reload redraws the slice from — and ``drawing_props`` resolves ``line`` back to the two
            transect points. (The in-memory cube itself does not serialise, exactly as for ``volume`` /
            ``isosurface``; what PV7 adds is that the transect config round-trips.)
        """
        from digitalearth.three_d.core.layer import drawing_props

        scene.cross_section(_cube(), [[0.0, 5.0], [11.0, 5.0]], name="xs")
        props = scene.get_layer("xs").symbology.props
        assert "line" in props, sorted(props)
        assert "resolution" in props, sorted(props)
        assert np.asarray(drawing_props(props)["line"]).shape == (2, 2)
