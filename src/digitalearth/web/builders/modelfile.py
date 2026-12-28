"""A 3-D model that is in a file, as an address a page can read.

A page is read by a browser, which cannot open a file beside the notebook or the script that made the page. So what the
file holds goes into the page, as an address that carries it.
"""

import json
import struct
from base64 import b64encode
from collections.abc import Mapping
from mimetypes import guess_type
from pathlib import Path
from typing import Any
from urllib.parse import unquote

__all__ = ["model_address"]

#: How a binary model starts, and the name of its part that is JSON.
_BINARY = b"glTF"
_JSON_PART = 0x4E4F534A

#: What a surface without a material is drawn with: plain white. deck.gl draws such a surface with no colour at all.
_PLAIN = {"pbrMetallicRoughness": {"metallicFactor": 0}}


def _carried(kind: str, content: bytes) -> str:
    """Return an address that carries a content.

    Args:
        kind: Its media type.
        content: What it carries.

    Returns:
        A `data:` address.
    """
    return f"data:{kind};base64,{b64encode(content).decode('ascii')}"


def _is_an_address(text: str) -> bool:
    """Whether a page can read a text as it stands.

    Args:
        text: The text.

    Returns:
        `True` for a web address, and for one that carries its content.
    """
    return "://" in text or text.startswith("data:")


def _carry_its_files(model: Mapping[str, Any], folder: Path) -> None:
    """Put the files a model refers to into it.

    Args:
        model: The model, whose references are changed in place.
        folder: Where the model is.

    Raises:
        ValueError: when it refers to a file outside its folder. A page is made to be given away, and a model from
            somewhere else must not take other files along.
    """
    for part in (*model.get("buffers", ()), *model.get("images", ())):
        name = part.get("uri")
        if not name or _is_an_address(name):
            continue
        file = (folder / unquote(name)).resolve()
        if not file.is_relative_to(folder.resolve()):
            raise ValueError(
                f"the model refers to {name!r}, which is outside its folder"
            )
        kind = guess_type(file.name)[0] or "application/octet-stream"
        part["uri"] = _carried(kind, file.read_bytes())


def _give_material(model: dict[str, Any]) -> None:
    """Give the surfaces of a model that have no material a plain one.

    Args:
        model: The model, changed in place.
    """
    bare = [
        surface
        for mesh in model.get("meshes", ())
        for surface in mesh["primitives"]
        if "material" not in surface
    ]
    if bare:
        materials = model.setdefault("materials", [])
        materials.append(_PLAIN)
        for surface in bare:
            surface["material"] = len(materials) - 1


def model_address(url: str) -> str:
    """Return the address a page reads a glTF model from.

    Args:
        url: The address of a `.gltf` or `.glb` model, or the path of one.

    Returns:
        The address as it is, or for a file one that carries the model and the files it refers to. A path without a file
        is also kept, as it may be one on the server the page will be on.

    Raises:
        ValueError: when the file is not a glTF model, or refers to a file outside its folder.
        FileNotFoundError: when a file it refers to is missing.

    Examples:
        - A web address is kept:
            ```python
            >>> from digitalearth.web.builders.modelfile import model_address
            >>> model_address("https://example.com/house.glb")
            'https://example.com/house.glb'

            ```
        - A file is carried:
            ```python
            >>> from digitalearth.web.builders.modelfile import model_address
            >>> model_address("examples/data/citymodel_lod2_building.gltf")[:28]
            'data:model/gltf+json;base64,'

            ```
    """
    if _is_an_address(url) or not Path(url).is_file():
        return url
    content = Path(url).read_bytes()
    binary = content.startswith(_BINARY)
    # A binary model is a head of 12 bytes, then parts of a length, a name and a content; the first one is the JSON.
    end = 20 + struct.unpack_from("<I", content, 12)[0] if binary else len(content)
    model = json.loads(content[20:end] if binary else content)
    _carry_its_files(model, Path(url).parent)
    _give_material(model)
    text = json.dumps(model, separators=(",", ":")).encode()
    if not binary:
        return _carried("model/gltf+json", text)
    text += b" " * (-len(text) % 4)
    parts = struct.pack("<II", len(text), _JSON_PART) + text + content[end:]
    head = struct.pack("<4sII", _BINARY, 2, 12 + len(parts))
    return _carried("model/gltf-binary", head + parts)
