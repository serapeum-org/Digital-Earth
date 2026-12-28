"""`WebMap.gltf()` puts a model that is in a file into the page, which could not open the file (#933)."""

import base64
import json
import struct
from pathlib import Path

import pytest

pytest.importorskip("maplibre")

from digitalearth.web import WebMap
from digitalearth.web.builders.modelfile import model_address

SAMPLE = Path("examples/data/citymodel_lod2_building.gltf")


def _carried(address: str) -> tuple[str, bytes]:
    """Return the media type and the content of a `data:` address."""
    head, _, content = address.partition(";base64,")
    return head.removeprefix("data:"), base64.b64decode(content)


def _binary(model: dict, content: bytes) -> bytes:
    """Return a model as a `.glb` file with one part beside the JSON."""
    text = json.dumps(model).encode()
    text += b" " * (-len(text) % 4)
    parts = struct.pack("<II", len(text), 0x4E4F534A) + text
    parts += struct.pack("<II", len(content), 0x004E4942) + content
    return struct.pack("<4sII", b"glTF", 2, 12 + len(parts)) + parts


@pytest.mark.parametrize(
    "address",
    [
        "https://example.com/house.glb",
        "data:model/gltf+json;base64,e30=",
        "models/on-the-server.glb",
    ],
)
def test_an_address_is_kept(address):
    """A page reads a web address by itself, and a path without a file may be one on its server."""
    assert model_address(address) == address


def test_a_file_is_carried_and_every_surface_has_a_material():
    """The rest of the model is what it was."""
    kind, content = _carried(model_address(str(SAMPLE)))
    model = json.loads(content)
    assert kind == "model/gltf+json"
    (surface,) = model["meshes"][0]["primitives"]
    assert model["materials"][surface.pop("material")] == {
        "pbrMetallicRoughness": {"metallicFactor": 0}
    }
    del model["materials"]
    assert model == json.loads(SAMPLE.read_text("utf-8"))


def test_a_material_is_kept(tmp_path):
    """Only what has none gets the plain one, after those the model has."""
    model = {
        "materials": [{"name": "brick"}],
        "meshes": [{"primitives": [{"material": 0}, {}]}],
    }
    file = tmp_path / "house.gltf"
    file.write_text(json.dumps(model), encoding="utf-8")
    read = json.loads(_carried(model_address(str(file)))[1])
    assert [each["material"] for each in read["meshes"][0]["primitives"]] == [0, 1]
    assert read["materials"][0] == {"name": "brick"}


def test_a_binary_model_keeps_its_other_part(tmp_path):
    """Its lengths are those of the new JSON."""
    file = tmp_path / "house.glb"
    file.write_bytes(_binary({"meshes": [{"primitives": [{}]}]}, b"vertices"))
    kind, content = _carried(model_address(str(file)))
    mark, version, length = struct.unpack_from("<4sII", content)
    size, name = struct.unpack_from("<II", content, 12)
    assert (kind, mark, version, length) == (
        "model/gltf-binary",
        b"glTF",
        2,
        len(content),
    )
    assert name == 0x4E4F534A
    assert size % 4 == 0
    assert (
        json.loads(content[20 : 20 + size])["meshes"][0]["primitives"][0]["material"]
        == 0
    )
    assert content[20 + size :] == struct.pack("<II", 8, 0x004E4942) + b"vertices"


def test_the_files_of_a_model_come_with_it(tmp_path):
    """Vertices and pictures can be files of their own; a web address stays one."""
    (tmp_path / "my vertices.bin").write_bytes(b"xyz")
    (tmp_path / "roof.png").write_bytes(b"png")
    file = tmp_path / "house.gltf"
    model = {
        "buffers": [{"uri": "my%20vertices.bin"}, {}],
        "images": [{"uri": "roof.png"}, {"uri": "https://example.com/wall.png"}],
    }
    file.write_text(json.dumps(model), encoding="utf-8")
    read = json.loads(_carried(model_address(str(file)))[1])
    assert _carried(read["buffers"][0]["uri"])[1] == b"xyz"
    assert _carried(read["images"][0]["uri"]) == ("image/png", b"png")
    assert read["images"][1]["uri"] == "https://example.com/wall.png"


def test_a_file_outside_the_folder_is_not_taken_along(tmp_path):
    """A model from somewhere else must not put a private file into a page that is given away."""
    (tmp_path / "secret.txt").write_text("mine", encoding="utf-8")
    folder = tmp_path / "model"
    folder.mkdir()
    file = folder / "house.gltf"
    file.write_text(json.dumps({"buffers": [{"uri": "../secret.txt"}]}), "utf-8")
    path = str(file)
    with pytest.raises(ValueError, match="outside its folder"):
        model_address(path)


def test_a_figure_keeps_the_path_and_the_page_the_model():
    """What is written down stays small."""
    web_map = WebMap().gltf(SAMPLE, lng=4.36, lat=52.01, name="house")
    description = web_map.figure_spec.to_dict()
    assert SAMPLE.name in json.dumps(description)
    assert "base64" not in json.dumps(description)
    again = type(web_map.figure_spec).from_dict(description)
    assert again == web_map.figure_spec
    drawn = web_map._renderer.drawn["house"].layer
    assert drawn["scenegraph"].startswith("data:model/gltf+json;base64,")
