"""Build the tile addresses of map services: a WMS, and a TiTiler server for COGs and STAC items.

Pure text in, text out. The result is a template a tile layer fills in per tile, so any backend that takes a tile
URL can draw it. Nothing here opens a connection.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote, unquote, urlencode, urlsplit

__all__ = ["titiler_url", "without_credentials", "wms_url"]

#: What a query parameter that lets someone in is called: `token`, `api_key`, `apikey`, `X-Amz-Signature`, `sig`, ….
_CREDENTIAL = re.compile(
    r"token|secret|signature|password|passwd|credential|auth|(?:^|[-_])(?:sig|key|pwd)$|apikey|accesskey|^x-amz-",
    re.IGNORECASE,
)

#: The bounding-box placeholders of a tile drawn by its extent rather than by its column and row.
BBOX = "{XMIN},{YMIN},{XMAX},{YMAX}"


def _service(url: Any, what: str) -> str:
    """Return a service address, refusing what is not one.

    Args:
        url: The caller's address.
        what: What it should be the address of, for the message.

    Returns:
        The address, without a trailing `?` or `&`.

    Raises:
        ValueError: when it is not an http or https address.
    """
    parts = urlsplit(url) if isinstance(url, str) else None
    if parts is None or parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"{what} must be an http(s) address; got {url!r}")
    return str(url).rstrip("?&")


def wms_url(
    url: str,
    layers: str | Sequence[str],
    *,
    styles: str | Sequence[str] = "",
    image_format: str = "image/png",
    transparent: bool = True,
    **parameters: Any,
) -> str:
    """Return the tile template of a WMS layer, in Web Mercator.

    Args:
        url: The service's address, with or without a query of its own.
        layers: The layer's name on the server, or several to draw as one picture.
        styles: A style per layer; empty takes the server's own.
        image_format: The picture format asked for.
        transparent: Whether the picture has no background. A server's own word for it, such as `"false"`, is taken too.
        **parameters: Anything else the server reads, such as `time="2024-01-01"`. A name given here wins.

    Returns:
        The template, with `{XMIN}`, `{YMIN}`, `{XMAX}` and `{YMAX}` left to fill in.

    Raises:
        ValueError: when `url` is not an http(s) address, or no layer is named.

    Examples:
        - A layer of a public service:
            ```python
            >>> from digitalearth.base.tile_urls import wms_url
            >>> template = wms_url("https://ows.example/wms", "OSM-WMS")
            >>> template.split("?")[0], "layers=OSM-WMS" in template, template.endswith("{YMAX}")
            ('https://ows.example/wms', True, True)

            ```
    """
    service = _service(url, "wms(url=...)")
    named = [layers] if isinstance(layers, str) else list(layers)
    if not named or not all(named):
        raise ValueError(f"wms() needs the name of at least one layer; got {layers!r}")
    # Text says what it says: `"FALSE"` is not true.
    clear = transparent if isinstance(transparent, str) else bool(transparent)
    query = {
        "service": "WMS",
        "version": "1.1.1",
        "request": "GetMap",
        "layers": ",".join(named),
        "styles": styles if isinstance(styles, str) else ",".join(styles),
        "srs": "EPSG:3857",
        "width": 256,
        "height": 256,
        "format": image_format,
        "transparent": str(clear).upper(),
        **parameters,
    }
    joined = "&" if "?" in service else "?"
    return f"{service}{joined}{urlencode(query, safe=',/:')}&bbox={BBOX}"


def titiler_url(
    server: str, kind: str, url: str, parameters: Mapping[str, Any] | None = None
) -> str:
    """Return the tile template a TiTiler server draws a raster by.

    Args:
        server: The server's address.
        kind: `"cog"` for a Cloud Optimized GeoTIFF, or `"stac"` for a STAC item.
        url: The raster's or the item's own address, as the *server* reaches it.
        parameters: What the server reads: `bidx`, `assets`, `rescale`, `colormap_name`, `expression`, …. `None`
            entries are left out, and a list is sent as the same name several times.

    Returns:
        The template, with `{Z}`, `{X}` and `{Y}` left to fill in.

    Raises:
        ValueError: when `server` is not an http(s) address, or `url` is empty.

    Examples:
        - One band of a COG, stretched between two values:
            ```python
            >>> from digitalearth.base.tile_urls import titiler_url
            >>> template = titiler_url("https://t.example", "cog", "s3://b/x.tif", {"bidx": [1], "rescale": "0,9"})
            >>> template.split("?")
            ['https://t.example/cog/tiles/WebMercatorQuad/{Z}/{X}/{Y}.png', 'url=s3%3A%2F%2Fb%2Fx.tif&bidx=1&rescale=0%2C9']

            ```
    """
    base = _service(server, "server=").rstrip("/")
    if not isinstance(url, str) or not url:
        raise ValueError(f"{kind}() needs the address of the raster; got {url!r}")
    asked = {
        key: value for key, value in (parameters or {}).items() if value is not None
    }
    query = urlencode({"url": url, **asked}, doseq=True)
    return f"{base}/{kind}/tiles/WebMercatorQuad/{{Z}}/{{X}}/{{Y}}.png?{query}"


def without_credentials(url: str) -> str:
    """Return an address without the parameters that let someone in, for writing it down.

    Args:
        url: A service's address or a tile template.

    Returns:
        The address with every other parameter as it was. The address of a raster inside it, as a tile server takes
        one, is cleaned the same way, and so is a user name before the host.

    Examples:
        - A key goes, and what was asked for stays:
            ```python
            >>> from digitalearth.base.tile_urls import without_credentials
            >>> without_credentials("https://a.b/wms?layers=roads&api_key=s3cret&bbox={XMIN},{YMIN}")
            'https://a.b/wms?layers=roads&bbox={XMIN},{YMIN}'

            ```
        - So does the signature of a file a tile server is pointed at:
            ```python
            >>> from digitalearth.base.tile_urls import without_credentials
            >>> without_credentials("https://t/cog?url=https%3A%2F%2Fs%2Fx.tif%3Fsig%3Dabc")
            'https://t/cog?url=https%3A%2F%2Fs%2Fx.tif'

            ```
    """
    address, _, query = url.partition("?")
    scheme, separator, rest = address.partition("://")
    host, slash, path = rest.partition("/")
    if separator:
        address = f"{scheme}://{host.rpartition('@')[2]}{slash}{path}"
    kept = []
    for part in query.split("&") if query else []:
        name, _, value = part.partition("=")
        if _CREDENTIAL.search(unquote(name)):
            continue
        inner = unquote(value)
        if "://" in inner and without_credentials(inner) != inner:
            part = f"{name}={quote(without_credentials(inner), safe='')}"
        kept.append(part)
    return f"{address}?{'&'.join(kept)}" if kept else address
