# 3-D scenes (PyVista)

`Scene3D` is the 3-D tier's host: one PyVista plotter and the layers drawn into it. It answers to the same
method names as the 2-D tiers wherever it can draw the same thing, and adds what only a 3-D scene has — relief,
volumes and isosurfaces, extruded polygons, a globe, and a camera that can orbit.

```python
from digitalearth.three_d import Scene3D

with Scene3D(off_screen=True) as scene:
    scene.terrain(dem, z_exaggeration=3.0)
    scene.colorbar()
    scene.screenshot("relief.png")
```

The tier needs the `3d` extra (`pip install digitalearth[3d]`). On a Linux machine with no display, see
[Headless 3-D rendering](headless_3d.md) before the first render.

## Where the methods come from

`Scene3D` composes a base with one mixin per capability, mirroring how the static `Map` is built, and every
method below is listed on `Scene3D` itself whichever class defines it:

| Capability              | Methods                                         | Defined on        |
|-------------------------|-------------------------------------------------|-------------------|
| Relief and flow         | `terrain`, `flow_texture`                       | `TerrainMixin`    |
| Imported models         | `import_model`, `place_model`, `pose_model`     | `MeshMixin`       |
| Points                  | `point_cloud`                                   | `PointCloudMixin` |
| 3-D fields              | `volume`, `isosurface`                          | `VolumeMixin`     |
| Lines, blocks, sections | `contours`, `blocks`, `slices`, `curtain`          | `SectionMixin`    |
| Vectors and extrusions  | `vectors`, `extruded_polygons`                  | `VectorMixin`     |
| Paths and solids        | `trajectories`, `trips`, `columns`, `tensors`   | `TrajectoryMixin`, `GlyphMixin` |
| Data on a sphere        | `globe`                                         | `GlobeMixin`      |
| Decoration              | `set_title`, `text`, `axes`, `orientation_axes` | `DecorationMixin` |
| Light and insets        | `sun`, `light`, `environment`, `inset`          | `DecorationMixin`, `LookMixin` |
| Colour keys             | `colorbar`, `legend`                            | `GuideMixin`      |
| Camera motion           | `orbit`, `tour`, `record`, `jupyter`            | `AnimationMixin`  |
| Camera and mouse        | `look_at`, `navigation`, `orientation_cube`     | `NavigationMixin` |
| Cutting                 | `clip_plane`, `clip_sphere`, `clip_to`, ...     | `InteractionMixin`, `CuttingMixin` |
| Measuring               | `measure`, `measure_angle`, `profile`           | `MeasureMixin`    |
| Pointing and selecting  | `enable_hover`, `features_in`, `enable_picking` | `SelectionMixin`, `InteractionMixin` |
| Live view               | `serve`, `dashboard`, `window`                  | `ServeMixin`, `WindowMixin` |
| Layers, view and output | everything else                                 | `Scene3DBase`     |

## Flat layers on a terrain or a globe

`points`, `lines`, `polygons`, `choropleth`, `labels` and `text` are flat map layers. Where they are drawn depends
on the scene:

- **On their own**, at height 0.
- **With a terrain**, still at height 0, where the relief usually hides them; the scene logs a warning when it does.
  Pass `drape=True` to lay them on the terrain, or the terrain's name when there are several.
- **With a globe**, on the sphere.

`offset=` lifts a layer off its ground: metres, or radii on a globe. `labels(pole=True)` joins each raised label to
its spot.

```python
with Scene3D() as scene:
    scene.terrain(dem)
    scene.contours(dem, interval=100, labels=True)
    scene.lines(roads, drape=True, color="red")
    scene.labels(towns, "name", drape=True, offset=500, pole=True)
```

## Models from other programs

`import_model()` picks the reader from the file ending:

| Ending                          | From                                  | What is kept                              | Needs              |
|---------------------------------|---------------------------------------|-------------------------------------------|--------------------|
| `.gltf`, `.glb`                 | most programs, city model exports     | materials, pictures, animations           | the `3d` extra     |
| `.fbx`, `.dae`, `.3mf`          | Blender, 3ds Max, SketchUp, 3-D print | colours, pictures beside the file, metres | the `models` extra |
| `.obj`, `.wrl`, `.vrml`, `.3ds` | older programs                        | the shape                                 | the `3d` extra     |
| `.stl`, `.ply`                  | scans and 3-D printing                | one surface                               | the `3d` extra     |

The `models` extra is installed with `pip install digitalearth[models]`. Its models arrive in metres and upright. What
its reader does not hand over is left out:

- Animations.
- Pictures packed inside the file. A warning names every picture that could not be shown.
- All but one of the colours of a 3MF object.

It refuses an FBX file with loose lines or edges, so export the model without them.

`place_model()` puts a model on the map:

```python
import numpy as np

east, north, height = 500_300, 5_000_200, 120
scene.import_model("turbine.fbx", name="turbine")
scene.place_model("turbine", np.array([[1, 0, 0, east], [0, 1, 0, north], [0, 0, 1, height], [0, 0, 0, 1]]))
```

A glTF model is drawn as it is written, with y up. To stand it upright too, use `[0, 0, -1, north]` and
`[0, 1, 0, height]` for the second and third row.

## Files, windows and other apps

`save()` picks what to write from the file ending:

| Ending                                   | What is written                                                          |
|------------------------------------------|--------------------------------------------------------------------------|
| `.png`, `.jpg`, `.tif`, ...              | a picture                                                                |
| `.svg`, `.pdf`, ...                      | a vector drawing of the view                                             |
| `.html`                                  | a web page that can be turned and zoomed                                 |
| `.glb`, `.gltf`, `.obj`, `.wrl`          | the whole scene as a 3-D model                                           |
| `.ply`, `.vtp`, `.stl`                   | the surface of the layer named by `layer=`                               |

Of the models, `.glb` is the one most viewers and web pages open. Of the surfaces, `.ply` keeps the layer's colours,
`.vtp` its values, and `.stl` neither.

An `.html` page can hold an animation too. It gets a slider and a play button, and can still be turned while it plays:

```python
def draw(scene, day):
    if "water" in scene.layer_ids:
        scene.remove_layer("water")
    scene.terrain(levels[day], name="water", clim=(0, 12))


scene.export_html("flood.html", frames=range(30), update=draw, fps=4)
```

`window()` opens a desktop window without stopping Python, so a scene can be built up while it is watched. It needs the
`qt` extra (`pip install digitalearth[qt]`).

A [Streamlit](https://streamlit.io) app shows a scene through its web page, with no package in between:

```python
import tempfile
from pathlib import Path

import streamlit as st

from digitalearth.three_d import Scene3D


@st.cache_data
def relief_page(path: str, factor: float) -> str:
    with tempfile.TemporaryDirectory() as folder, Scene3D(off_screen=True) as scene:
        scene.terrain(path, z_exaggeration=factor)
        return Path(scene.export_html(Path(folder) / "scene.html")).read_text("utf-8")


factor = st.slider("Vertical exaggeration", 1.0, 5.0, 2.0)
st.iframe(relief_page("dem.tif", factor), height=450)
```

## The plotter is built on first use

Creating a scene does not open a render window or import PyVista; the plotter is built the first time
something is drawn or the `plotter` property is read. A scene can therefore be described — its layers listed,
its `figure_spec` taken — without a renderer, and `Scene3D.from_figure` draws a figure described elsewhere.

::: digitalearth.three_d.scene3d.Scene3D
    options:
      inherited_members: true
      docstring_options:
        warn_missing_types: false
      members:
        - terrain
        - flow_texture
        - import_model
        - model_animations
        - pose_model
        - point_cloud
        - volume
        - restyle_volume
        - isosurface
        - contours
        - blocks
        - slices
        - curtain
        - vectors
        - extruded_polygons
        - trajectories
        - trips
        - set_time
        - columns
        - tensors
        - globe
        - set_title
        - text
        - axes
        - orientation_axes
        - sun
        - light
        - environment
        - inset
        - colorbar
        - legend
        - orbit
        - tour
        - look_at
        - navigation
        - orientation_cube
        - record
        - jupyter
        - clip_plane
        - clip_box
        - clip_sphere
        - clip_to
        - slice_path
        - add_button
        - on_key
        - place_model
        - move_model
        - measure
        - measure_angle
        - enable_measuring
        - profile
        - enable_profile
        - enable_hover
        - disable_hover
        - features_in
        - enable_picking
        - serve
        - dashboard
        - layer_ids
        - layers
        - get_layer
        - move_layer
        - remove_layer
        - replace_layer
        - set_visible
        - figure_spec
        - from_figure
        - draw_figure
        - add_mesh
        - add_volume
        - actor_of
        - mesh_of
        - held_objects
        - camera
        - view
        - vertical_exaggeration
        - plotter
        - renderer
        - render
        - screenshot
        - save
        - window
        - export_html
        - show
        - close
