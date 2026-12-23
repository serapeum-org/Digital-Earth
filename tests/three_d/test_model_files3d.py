"""Models read through the optional reader: FBX, COLLADA and 3MF."""

import json
import logging
import re
import sys
import tempfile
import zipfile

import numpy as np
import pytest
from matplotlib.image import imsave

from digitalearth.base.spec import FigureSpec
from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")
pytest.importorskip("assimp_py")

#: A square of 200 by 200 units, standing in x and y, where y is up.
COLLADA = """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="cm" meter="0.01"/><up_axis>Y_UP</up_axis></asset>
  <library_images><image id="img"><init_from>{image}</init_from></image></library_images>
  <library_effects><effect id="fx"><profile_COMMON>
    <newparam sid="s"><surface type="2D"><init_from>img</init_from></surface></newparam>
    <newparam sid="t"><sampler2D><source>s</source></sampler2D></newparam>
    <technique sid="c"><lambert><diffuse>{diffuse}</diffuse></lambert></technique>
  </profile_COMMON></effect></library_effects>
  <library_materials><material id="mat"><instance_effect url="#fx"/></material></library_materials>
  <library_geometries><geometry id="g"><mesh>
    <source id="p"><float_array id="pa" count="12">0 0 0 200 0 0 200 200 0 0 200 0</float_array>
      <technique_common><accessor source="#pa" count="4" stride="3">
        <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
      </accessor></technique_common></source>
    <source id="u"><float_array id="ua" count="8">0 0 1 0 1 1 0 1</float_array>
      <technique_common><accessor source="#ua" count="4" stride="2">
        <param name="S" type="float"/><param name="T" type="float"/>
      </accessor></technique_common></source>
    <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
    <polylist material="m" count="1"><input semantic="VERTEX" source="#v" offset="0"/>
      <input semantic="TEXCOORD" source="#u" offset="0" set="0"/>
      <vcount>4</vcount><p>0 1 2 3</p></polylist>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="vs">{nodes}</visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#vs"/></scene>
</COLLADA>"""

NODE = """<node><translate>{x} 0 0</translate><instance_geometry url="#g"><bind_material><technique_common>
  <instance_material symbol="m" target="#mat"><bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD"
  input_set="0"/></instance_material></technique_common></bind_material></instance_geometry></node>"""

#: A triangle of 100 by 100 centimetres, standing in x and y, where y is up.
FBX = """; FBX 7.4.0 project file
FBXHeaderExtension:  {{
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}}
GlobalSettings:  {{
    Version: 1000
    Properties70:  {{
        P: "UnitScaleFactor", "double", "Number", "",1
    }}
}}
Objects:  {{
    Geometry: 100, "Geometry::", "Mesh" {{
        Vertices: *9 {{
            a: 0,0,0,100,0,0,0,100,0
        }}
        PolygonVertexIndex: *3 {{
            a: 0,1,-3
        }}
        GeometryVersion: 124
        LayerElementMaterial: 0 {{
            Version: 101
            Name: ""
            MappingInformationType: "AllSame"
            ReferenceInformationType: "IndexToDirect"
            Materials: *1 {{
                a: 0
            }}
        }}
        Layer: 0 {{
            Version: 100
            LayerElement:  {{
                Type: "LayerElementMaterial"
                TypedIndex: 0
            }}
        }}
    }}
    Model: 200, "Model::tri", "Mesh" {{
        Version: 232
    }}
    Material: 300, "Material::paint", "" {{
        Version: 102
        ShadingModel: "lambert"
        Properties70:  {{
            P: "DiffuseColor", "Color", "", "A",1,0,0
            P: "Opacity", "double", "Number", "",{opacity}
        }}
    }}
}}
Connections:  {{
    C: "OO",200,0
    C: "OO",100,200
    C: "OO",300,200
}}
"""

THREE_MF = """<?xml version="1.0" encoding="UTF-8"?>
<model {unit} xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
 <resources><object id="1" type="model"><mesh>
  <vertices><vertex x="0" y="0" z="0"/><vertex x="50" y="0" z="0"/><vertex x="0" y="50" z="0"/>
   <vertex x="0" y="0" z="50"/></vertices>
  <triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/><triangle v1="1" v2="2" v3="3"/>
   <triangle v1="2" v2="0" v3="3"/></triangles>
 </mesh></object></resources><build><item objectid="1"/></build></model>"""

RELATIONS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rel0"
 Target="/3D/3dmodel.model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>"""


def _collada(file, image=None, places=(0,)):
    """Write squares, painted with a picture or blue."""
    diffuse = '<texture texture="t" texcoord="UVMap"/>'
    if image is None:
        diffuse = "<color>0 0 1 1</color>"
    nodes = "".join(NODE.format(x=x) for x in places)
    text = COLLADA.format(image=image or "none.png", diffuse=diffuse, nodes=nodes)
    file.write_text(text, encoding="utf-8")
    return file


def _fbx(file, opacity=1):
    """Write a red triangle."""
    file.write_text(FBX.format(opacity=opacity), encoding="utf-8")
    return file


def _fbx_with(folder, pictures, laid_out=True):
    """Write a red triangle whose material has pictures, by what each is for."""
    text = FBX.format(opacity=1)
    objects, links = "", ""
    for number, (use, name) in enumerate(pictures.items(), 400):
        objects += f"""    Texture: {number}, "Texture::{name}", "" {{
        Type: "TextureVideoClip"
        Version: 202
        FileName: "{name}.png"
        RelativeFilename: "{name}.png"
    }}
"""
        links += f'    C: "OP",{number},300, "{use}"\n'
    if laid_out:
        places = """        LayerElementUV: 0 {
            Version: 101
            Name: "map"
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            UV: *6 {
                a: 0,0,1,0,0,1
            }
        }
        Layer: 0 {
            LayerElement:  {
                Type: "LayerElementUV"
                TypedIndex: 0
            }
"""
        text = text.replace("        Layer: 0 {\n", places)
    text = text.replace("    Model: 200", objects + "    Model: 200", 1)
    text = text.replace('    C: "OO",300,200\n', '    C: "OO",300,200\n' + links)
    file = folder / "painted.fbx"
    file.write_text(text, encoding="utf-8")
    return file


def _three_mf(file, unit='unit="millimeter"'):
    """Write a corner of 50 units."""
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("_rels/.rels", RELATIONS)
        archive.writestr("3D/3dmodel.model", THREE_MF.format(unit=unit))
    return file


def _quarters(file):
    """Write a picture that is red, green, blue and white from its top left, row by row."""
    imsave(file, np.array([[[1, 0, 0], [0, 1, 0]], [[0, 0, 1], [1, 1, 1]]], "float64"))
    return file


@pytest.fixture
def scene():
    """Yield a small scene."""
    with Scene3D(off_screen=True, window_size=(200, 200)) as scene:
        yield scene


def _extent(scene, name="m"):
    """Return a layer's bounds."""
    return np.round(scene.actor_of(name).GetBounds(), 4).tolist()


class TestSizes:
    """A model arrives in metres, whatever its file is written in."""

    def test_a_collada_model_and_its_copies(self, scene, tmp_path):
        """Each at its own place."""
        file = _collada(tmp_path / "m.dae", places=(0, 500))
        scene.import_model(file, name="m")
        assert _extent(scene) == [0, 7, 0, 0, 0, 2]

    def test_an_fbx_model(self, scene, tmp_path):
        """These are in centimetres unless they say otherwise."""
        scene.import_model(_fbx(tmp_path / "M.FBX"), name="m")
        assert _extent(scene) == [0, 1, 0, 0, 0, 1]

    @pytest.mark.parametrize("kind", ["dae", "fbx"])
    def test_a_file_with_z_up(self, scene, tmp_path, kind):
        """Is left lying where one with y up is stood upright."""
        if kind == "dae":
            model, size = _collada(tmp_path / "m.dae"), 2
            old, new = "Y_UP", "Z_UP"
        else:
            model, size = _fbx(tmp_path / "m.fbx"), 1
            old = 'P: "UnitScaleFactor"'
            axes = {"UpAxis": 2, "UpAxisSign": 1, "FrontAxis": 1, "FrontAxisSign": -1}
            axes |= {"CoordAxis": 0, "CoordAxisSign": 1}
            said = [f'P: "{k}", "int", "Integer", "",{v}' for k, v in axes.items()]
            new = "\n        ".join([*said, old])
        model.write_text(model.read_text("utf-8").replace(old, new), "utf-8")
        scene.import_model(model, name="m")
        assert _extent(scene) == [0, size, 0, size, 0, 0]

    @pytest.mark.parametrize(
        "unit, size",
        [('unit="millimeter"', 0.05), ("", 0.05), ('unit="meter"', 50)],
    )
    def test_a_3mf_model(self, scene, tmp_path, unit, size):
        """In millimetres when it names no unit."""
        scene.import_model(_three_mf(tmp_path / "m.3mf", unit), name="m")
        assert _extent(scene) == [0, size] * 3


class TestLooks:
    """A model is drawn in its own colours."""

    @staticmethod
    def _seen(scene):
        """Return what is seen from the front."""
        scene.view("front")
        return scene.screenshot()[..., :3].astype(int)

    def test_a_plain_colour(self, scene, tmp_path):
        """Blue, as its material says."""
        scene.import_model(_collada(tmp_path / "m.dae"), name="m")
        red, _, blue = self._seen(scene)[100, 100]
        assert blue > 3 * red

    @pytest.mark.parametrize("opacity, seen", [(1, 1), (0.25, 0.25), (0, 1)])
    def test_an_opacity(self, scene, tmp_path, opacity, seen):
        """Of 0, which some programs write for a solid material, is taken for solid."""
        scene.import_model(_fbx(tmp_path / "m.fbx", opacity), name="m")
        part = scene.actor_of("m").GetParts().GetItemAsObject(0)
        assert part.GetProperty().GetOpacity() == pytest.approx(seen)

    def test_colours_of_its_corners(self, scene, tmp_path):
        """Go before the material's."""
        model = _collada(tmp_path / "m.dae")
        text = model.read_text(encoding="utf-8")
        green = """<source id="k"><float_array id="ka" count="12">0 1 0 0 1 0 0 1 0 0 1 0</float_array>
          <technique_common><accessor source="#ka" count="4" stride="3"><param name="R" type="float"/>
          <param name="G" type="float"/><param name="B" type="float"/></accessor></technique_common></source>
          <vertices id="v">"""
        text = text.replace('<vertices id="v">', green)
        paint = '<input semantic="COLOR" source="#k" offset="0"/><vcount>'
        model.write_text(text.replace("<vcount>", paint), encoding="utf-8")
        scene.import_model(model, name="m")
        red, seen, blue = self._seen(scene)[100, 100]
        assert seen > 3 * max(red, blue)

    @pytest.mark.parametrize(
        "written", ["{name}", "{folder}/{name}", r"C:\work\maps\{name}"]
    )
    def test_a_picture_beside_the_model(self, scene, tmp_path, written):
        """The right way up, also when the file names the folder of whoever made it."""
        image = _quarters(tmp_path / "paint.png")
        named = written.format(name=image.name, folder="elsewhere")
        scene.import_model(_collada(tmp_path / "m.dae", named), name="m")
        seen = self._seen(scene)
        corners = [seen[r, c].argmax() for r, c in ((80, 80), (80, 120), (120, 80))]
        assert corners == [0, 1, 2]
        assert np.ptp(seen[120, 120]) < 20

    def test_a_tga_picture(self, scene, tmp_path):
        """Older models are full of them."""
        header = bytes([0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 24, 0])
        # Row by row from the bottom, blue first: blue and white, then red and green.
        pixels = bytes([255, 0, 0, 255, 255, 255, 0, 0, 255, 0, 255, 0])
        (tmp_path / "paint.tga").write_bytes(header + pixels)
        scene.import_model(_collada(tmp_path / "m.dae", "paint.tga"), name="m")
        seen = self._seen(scene)
        corners = [seen[r, c].argmax() for r, c in ((80, 80), (80, 120), (120, 80))]
        assert corners == [0, 1, 2]

    @pytest.mark.parametrize("use", ["DiffuseColor", "Maya|baseColor"])
    def test_a_bump_map_is_not_the_colour(self, scene, tmp_path, use):
        """Although it is a picture of the same material, and the last one named."""
        imsave(tmp_path / "paint.png", np.full((2, 2, 3), [1.0, 0, 0]))
        imsave(tmp_path / "bumps.png", np.full((2, 2, 3), [0.5, 0.5, 1]))
        scene.import_model(_fbx_with(tmp_path, {use: "paint", "NormalMap": "bumps"}))
        red, green, blue = self._seen(scene)[130, 70]
        assert red > 3 * max(green, blue)

    def test_a_glow_map_leaves_the_colour(self, scene, tmp_path, caplog):
        """There is no picture to miss."""
        imsave(tmp_path / "glow.png", np.ones((2, 2, 3)))
        with caplog.at_level(logging.WARNING):
            scene.import_model(_fbx_with(tmp_path, {"EmissiveColor": "glow"}))
        red, green, _ = self._seen(scene)[130, 70]
        assert red > 3 * green
        assert "drawn without" not in caplog.text

    def test_a_picture_without_a_place_on_the_surface(self, scene, tmp_path, caplog):
        """Leaves the material's colour, and is named."""
        imsave(tmp_path / "paint.png", np.ones((2, 2, 3)))
        model = _fbx_with(tmp_path, {"DiffuseColor": "paint"}, laid_out=False)
        with caplog.at_level(logging.WARNING):
            scene.import_model(model)
        red, green, _ = self._seen(scene)[130, 70]
        assert red > 3 * green
        assert "paint.png" in caplog.text

    def test_a_second_set_of_picture_coordinates(self, scene, tmp_path):
        """Is used when the picture is laid out by it."""
        model = _collada(tmp_path / "m.dae", _quarters(tmp_path / "paint.png").name)
        text = model.read_text(encoding="utf-8")
        first = """<source id="w"><float_array id="wa" count="8">0 0 0 0 0 0 0 0</float_array>
          <technique_common><accessor source="#wa" count="4" stride="2"><param name="S" type="float"/>
          <param name="T" type="float"/></accessor></technique_common></source><vertices"""
        text = text.replace("<vertices", first)
        both = '<input semantic="TEXCOORD" source="#{}" offset="0" set="{}"/>'
        text = text.replace(
            both.format("u", 0), both.format("w", 0) + both.format("u", 1)
        )
        text = text.replace('input_set="0"', 'input_set="1"')
        model.write_text(text, encoding="utf-8")
        scene.import_model(model, name="m")
        seen = self._seen(scene)
        corners = [seen[r, c].argmax() for r, c in ((80, 80), (80, 120), (120, 80))]
        assert corners == [0, 1, 2]

    @pytest.mark.parametrize("name", ["paint.png", "paint.tga"])
    @pytest.mark.parametrize("there", [True, False])
    def test_a_picture_that_cannot_be_read(self, scene, tmp_path, caplog, name, there):
        """Is named, and the model is drawn without it."""
        if there:
            (tmp_path / name).write_text("not a picture")
        model = _collada(tmp_path / "m.dae", name)
        with caplog.at_level(logging.WARNING):
            scene.import_model(model, name="m")
        assert name in caplog.text
        assert _extent(scene) == [0, 2, 0, 0, 0, 2]


class TestALayerLikeAnyOther:
    """Placed, hidden, stored and shared as the other models are."""

    def test_it_is_placed_and_hidden(self, scene, tmp_path):
        """As one thing."""
        scene.import_model(_fbx(tmp_path / "m.fbx"), name="m")
        move = [[1, 0, 0, 10], [0, 1, 0, 20], [0, 0, 1, 30], [0, 0, 0, 1]]
        scene.place_model("m", move)
        assert _extent(scene) == [10, 11, 20, 20, 30, 31]
        assert scene.model_animations("m") == {}
        scene.remove_layer("m")
        assert scene.layer_ids == []

    def test_it_is_read_again_from_a_stored_figure(self, scene, tmp_path):
        """From its file."""
        scene.import_model(_fbx(tmp_path / "m.fbx"), name="m")
        stored = json.loads(json.dumps(scene.figure_spec.to_dict()))
        with Scene3D.from_figure(FigureSpec.from_dict(stored)) as other:
            assert _extent(other) == [0, 1, 0, 0, 0, 1]

    def test_it_is_in_an_animated_page(self, scene, tmp_path):
        """Shown on every frame."""
        scene.import_model(_fbx(tmp_path / "m.fbx"), name="m")
        page = scene.export_html(
            tmp_path / "p.html", frames=[0, 1], update=lambda s, frame: None
        )
        shows = re.search(r"shows = (\[.*?\]), labels", page_text(page)).group(1)
        assert json.loads(shows) == [[0, 1]]


def page_text(file):
    """Return a page's text."""
    with open(file, encoding="utf-8") as page:
        return page.read()


class TestFilesThatCannotBeRead:
    """Refused by name, before a layer is added."""

    def test_a_name_in_another_script(self, scene, tmp_path):
        """Is no reason: the reader cannot open one on Windows, so it is given a copy."""
        folder = tmp_path / "дом"
        folder.mkdir()
        _quarters(folder / "صورة.png")
        scene.import_model(_collada(folder / "بيت.dae", "صورة.png"), name="m")
        assert _extent(scene) == [0, 2, 0, 0, 0, 2]
        part = scene.actor_of("m").GetParts().GetItemAsObject(0)
        assert part.GetTexture() is not None

    def test_a_folder_for_copies_in_another_script(self, scene, tmp_path, monkeypatch):
        """As for a user whose name is, so that another folder has to do."""
        home = tmp_path / "Müller"
        home.mkdir()
        spare = tmp_path / "spare"
        spare.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(home))
        monkeypatch.setenv("PUBLIC", str(spare))
        scene.import_model(_fbx(home / "m.fbx"), name="m")
        assert _extent(scene) == [0, 1, 0, 0, 0, 1]
        assert list(spare.iterdir()) == []

    def test_no_folder_for_a_copy(self, scene, tmp_path, monkeypatch):
        """The reader's word for it would name a file nobody knows."""

        def _refuse(file, steps):
            raise FileNotFoundError(file)

        model = _fbx(tmp_path / "m.fbx")
        monkeypatch.setattr(sys.modules["assimp_py"], "import_file", _refuse)
        with pytest.raises(ValueError, match="m.fbx.*plain ASCII name for a copy"):
            scene.import_model(model)

    def test_an_edge_the_reader_stumbles_over(self, scene, tmp_path):
        """It refuses the whole model, so say what to do about it."""
        model = _fbx(tmp_path / "m.fbx")
        text = model.read_text(encoding="utf-8")
        text = text.replace(
            "*3 {\n            a: 0,1,-3", "*5 {\n            a: 0,1,-3,0,-2"
        )
        model.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="m.fbx.*loose lines or edges"):
            scene.import_model(model)

    def test_a_missing_file(self, scene, tmp_path):
        """As for the other models."""
        with pytest.raises(FileNotFoundError, match="gone.fbx"):
            scene.import_model(tmp_path / "gone.fbx")
        assert scene.layer_ids == []

    @pytest.mark.parametrize("what", ["text", "a scene with nothing in it"])
    def test_a_file_that_is_no_model(self, scene, tmp_path, what):
        """Or holds none."""
        broken = _collada(tmp_path / "broken.dae", places=())
        if what == "text":
            broken.write_text("not a model")
        with pytest.raises(ValueError, match="broken.dae.*is no .dae model"):
            scene.import_model(broken)
        assert scene.layer_ids == []

    def test_loose_lines_are_left_out(self, scene, tmp_path):
        """And the surfaces beside them are read, although the reader refuses such a file."""
        model = _collada(tmp_path / "m.dae")
        text = model.read_text(encoding="utf-8")
        line = """<lines count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1</p></lines>
          <linestrips count="0"/><polylist"""
        model.write_text(text.replace("<polylist", line), encoding="utf-8")
        scene.import_model(model, name="m")
        assert _extent(scene) == [0, 2, 0, 0, 0, 2]
        assert line in model.read_text(encoding="utf-8")

    def test_without_the_extra(self, scene, tmp_path, monkeypatch):
        """It says what to install."""
        model = _fbx(tmp_path / "m.fbx")
        monkeypatch.setitem(sys.modules, "assimp_py", None)
        with pytest.raises(ImportError, match=r"digitalearth\[models\]"):
            scene.import_model(model)
        assert scene.layer_ids == []
