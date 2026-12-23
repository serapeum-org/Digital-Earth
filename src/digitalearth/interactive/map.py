"""InteractiveMap — the public interactive-2D scene, composed from the base + capability mixins.

A thin composition, mirroring the 2-D ``Map(GeoLayerBase, RasterMixin, …)`` and 3-D
``Scene3D(Scene3DBase, TerrainMixin, …)`` patterns: all behaviour lives in
:class:`~digitalearth.interactive.core.base.InteractiveMapBase` and the capability mixins; this module only
assembles them. Builder methods return ``self`` so calls chain::

    from digitalearth.interactive import InteractiveMap

    InteractiveMap().field(dem).choropleth(gdf, column="pop").basemap().save("map.html")
"""

from digitalearth.interactive.app.annotations import AnnotationMixin
from digitalearth.interactive.app.companion import CompanionMixin
from digitalearth.interactive.app.dashboard import DashboardMixin
from digitalearth.interactive.app.interaction import InteractionMixin
from digitalearth.interactive.app.live import LiveMixin
from digitalearth.interactive.app.selection import SelectionMixin
from digitalearth.interactive.builders.bigdata import BigDataMixin
from digitalearth.interactive.builders.mesh import MeshMixin
from digitalearth.interactive.builders.raster import RasterMixin
from digitalearth.interactive.builders.tracks import TrackMixin
from digitalearth.interactive.builders.vector import VectorMixin
from digitalearth.interactive.core.base import InteractiveMapBase
from digitalearth.interactive.decoration.decoration import DecorationMixin
from digitalearth.interactive.legends.legend import LegendMixin
from digitalearth.interactive.temporal.animation import AnimationMixin
from digitalearth.interactive.temporal.temporal import TemporalMixin
from digitalearth.interactive.view.projection import ProjectionMixin


class InteractiveMap(
    RasterMixin,
    VectorMixin,
    MeshMixin,
    TrackMixin,
    BigDataMixin,
    TemporalMixin,
    DecorationMixin,
    LegendMixin,
    InteractionMixin,
    SelectionMixin,
    AnnotationMixin,
    CompanionMixin,
    LiveMixin,
    ProjectionMixin,
    AnimationMixin,
    DashboardMixin,
    InteractiveMapBase,
):
    """Interactive 2-D web map: pan/zoom/hover Bokeh layers built from pyramids data.

    The interactive sibling of the static :class:`~digitalearth.static.map.Map`: raster/vector builders
    turn pyramids objects into GeoViews elements (reprojected to the display CRS through pyramids first),
    register them as layers, and ``render()``/``save()`` compose them into one overlay. Needs the optional
    ``interactive`` extra (``pip install 'digitalearth[interactive]'``) only when a builder/render method
    is actually called — importing this module works without it.

    Examples:
        - Importing and constructing needs no HoloViz engine:
            ```python
            >>> from digitalearth.interactive import InteractiveMap
            >>> m = InteractiveMap(crs=3857, width=800, height=600)
            >>> m.layers
            []

            ```
        - Layers register in overlay order and the builders chain:
            ```python
            >>> from digitalearth.interactive import InteractiveMap
            >>> m = InteractiveMap()
            >>> m.add_layer("dem").add_layer("basemap") is m
            True
            >>> m.layers
            ['dem', 'basemap']

            ```
        - With the ``interactive`` extra installed, a raster becomes a pan/zoom web map:
            ```python
            >>> from pyramids.dataset import Dataset                      # doctest: +SKIP
            >>> dem = Dataset.read_file("examples/data/acc4000.tif")      # doctest: +SKIP
            >>> InteractiveMap().field(dem).basemap().save("map.html").name  # doctest: +SKIP
            'map.html'

            ```

    See Also:
        digitalearth.static.map.Map: the static matplotlib sibling of this scene.
        digitalearth.three_d.scene3d.Scene3D: the true-3D (PyVista) sibling.
    """
