"""A layer's style as a file that other mapping programs read: SLD and QML.

SLD is the open standard, which map servers and desktop programs take. QML is QGIS's own format. Both say which colour
each class of a column gets, and how a line or a marker is drawn, and that is what is exchanged here.

The files are read with the standard library's tag reader and not with an XML parser. It takes the few elements these
formats use, and expands nothing a file declares, so a file from a stranger is only text.
"""

import math
import os
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from digitalearth.base.spec import Scale
from digitalearth.base.symbology import MISSING_COLOR, categorical_colors

__all__ = ["LayerStyle", "StyleClass", "hex_color"]

#: What a layer of features can be made of.
_SHAPES = ("polygon", "line", "point")

#: How many pixels a unit of length is, on a screen of 96 dots per inch.
_PIXELS = {"mm": 96 / 25.4, "point": 96 / 72, "pixel": 1.0, "inch": 96.0}

#: What a colour is when a file does not name one.
_NO_COLOR = "#808080"


@dataclass(frozen=True)
class StyleClass:
    """One colour of a style, and what it stands for.

    Attributes:
        color: The colour, as `#rrggbb`.
        label: What a key calls it.
        value: The value of the column that gets it, for a style by category.
        low: Where its range starts, for a style by range; minus infinity when it has no start.
        high: Where its range ends, or infinity. The range takes this value in only when it is the last.
    """

    color: str
    label: str = ""
    value: Any = None
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class LayerStyle:
    """How a layer of features is drawn, in the terms SLD and QML have.

    Attributes:
        shape: `"polygon"`, `"line"` or `"point"`.
        classes: The colours. One, when the layer is drawn in a single colour.
        column: The column the classes are of; `None` for a single colour.
        opacity: How solid the colours are, from 0 to 1. An outline is always solid.
        outline_color: The outline of a polygon or a marker; `None` for none.
        width: The width of a line or an outline, in pixels.
        size: The width of a marker, in pixels.
        name: What the layer is called.

    Raises:
        ValueError: for a shape that is not one of the three, or for no classes.

    Examples:
        - Write a style, and read it back:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> from digitalearth.base.stylefiles import LayerStyle, StyleClass
            >>> low, high = StyleClass("#ffeda0", low=0, high=10), StyleClass("#f03b20", low=10, high=50)
            >>> style = LayerStyle("polygon", (low, high), column="depth", name="Floods")
            >>> with tempfile.TemporaryDirectory() as folder:
            ...     again = LayerStyle.read(style.write(Path(folder) / "floods.sld"))
            >>> again.column, [(each.color, each.low, each.high) for each in again.classes]
            ('depth', [('#ffeda0', 0.0, 10.0), ('#f03b20', 10.0, 50.0)])

            ```
    """

    shape: str
    classes: tuple[StyleClass, ...]
    column: str | None = None
    opacity: float = 1.0
    outline_color: str | None = None
    width: float = 1.0
    size: float = 8.0
    name: str = "layer"

    def __post_init__(self) -> None:
        """Refuse a style that says nothing."""
        if self.shape not in _SHAPES:
            raise ValueError(f"shape is one of {list(_SHAPES)}; got {self.shape!r}")
        if not self.classes:
            raise ValueError("a style needs one or more classes")

    @classmethod
    def from_scale(
        cls, shape: str, column: str, scale: Scale, colors: Sequence[str], **look: Any
    ) -> "LayerStyle":
        """Return the style of a layer from the scale it was coloured through.

        Args:
            shape: What its features are.
            column: The column it is coloured by.
            scale: The scale.
            colors: The colour of each class, in the scale's order.
            **look: The other attributes.

        Returns:
            The style, with a class for each of the scale's.

        Raises:
            ValueError: when the scale is a continuous ramp, which neither format has for features.

        Examples:
            - Two classes of depth:
                ```python
                >>> from digitalearth.base.spec import Scale
                >>> from digitalearth.base.stylefiles import LayerStyle
                >>> scale = Scale(0.0, 9.0, breaks=(0.0, 4.0, 9.0))
                >>> style = LayerStyle.from_scale("line", "depth", scale, ["#ffffff", "#000000"])
                >>> [(each.low, each.high) for each in style.classes]
                [(0.0, 4.0), (4.0, 9.0)]

                ```
        """
        if scale.is_categorical:
            classes = [
                StyleClass(hex_color(color), value=value)
                for value, color in zip(scale.categories, colors)
            ]
        elif scale.is_classified:
            classes = [
                StyleClass(hex_color(color), low=low, high=high)
                for (low, high), color in zip(scale.class_ranges(), colors)
            ]
        else:
            raise ValueError(
                f"the colours follow {column!r} without steps, and a style file has classes only; draw the layer with "
                "scheme= first"
            )
        return cls(shape, tuple(classes), column=column, **look)

    @property
    def is_categorical(self) -> bool:
        """Whether each class stands for one value of the column."""
        return self.column is not None and self.classes[0].low is None

    def write(self, path: str | os.PathLike[str]) -> Path:
        """Write the style to a file.

        Args:
            path: Where. A name ending in `.sld` or `.qml` says which format.

        Returns:
            The path.

        Raises:
            ValueError: for another ending.
        """
        target = Path(path)
        text = _format_of(target).written(self)
        target.write_text(text, encoding="utf-8")
        return target

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> "LayerStyle":
        """Read a style from a file.

        Args:
            path: An `.sld` or `.qml` file.

        Returns:
            The style. What a file says beyond it — labels, patterns, several layers of symbols — is left out.

        Raises:
            FileNotFoundError: when there is no such file.
            ValueError: for another ending; for a file that styles no features by one column, such as a raster's; or for
                a rule that is not one value or one range.
        """
        source = Path(path)
        form = _format_of(source)
        reader = _Tags()
        reader.feed(source.read_text(encoding="utf-8-sig"))
        reader.close()
        return form.read(reader.root, source.name)

    def _edges(self, features: Any) -> list[float]:
        """Return where the ranges start and end, the first and the last at the data's own ends when they have none.

        Args:
            features: The table to be drawn, or `None`.

        Raises:
            ValueError: when there is a gap between two ranges, or a range has no end and there is no table.
        """
        edges = [float(each.low or 0.0) for each in self.classes]
        ends = [float(each.high or 0.0) for each in self.classes]
        if edges[1:] != ends[:-1]:
            raise ValueError("the ranges of this style do not follow each other")
        edges.append(ends[-1])
        if all(map(math.isfinite, edges)):
            return edges
        if features is None:
            raise ValueError(
                "a range of this style has no end, so it needs the table to be drawn: options(features)"
            )
        held = features[self.column].dropna()
        edges[0] = max(edges[0], min(float(held.min()), edges[1]))
        edges[-1] = min(edges[-1], max(float(held.max()), edges[-2]))
        return edges

    def options(self, features: Any = None) -> dict[str, Any]:
        """Return the style as the options of `choropleth()` and `points()`.

        Args:
            features: The table to be drawn. A style by category needs it, because a map gives colours only to the
                values its data has, and so does one whose first or last range has no end.

        Returns:
            `column`, `scheme` and `cmap`.

        Raises:
            KeyError: when the table lacks the column.
            ValueError: for a style of a single colour, for ranges with a gap between them, or when the table is needed
                and not given.

        Examples:
            - A value the style does not name takes the colour of missing data:
                ```python
                >>> import pandas as pd
                >>> from digitalearth.base.stylefiles import LayerStyle, StyleClass
                >>> style = LayerStyle("polygon", (StyleClass("#006400", value="forest"),), column="cover")
                >>> options = style.options(pd.DataFrame({"cover": ["forest", "town"]}))
                >>> options["scheme"], options["cmap"].colors
                ('categorical', ['#006400', '#cccccc'])

                ```
        """
        from matplotlib.colors import ListedColormap

        if self.column is None:
            raise ValueError("a style of a single colour has no column to draw by")
        if features is not None and self.column not in features.columns:
            raise KeyError(f"the table has no column {self.column!r}")
        if not self.is_categorical:
            edges = self._edges(features)
            # A range the data does not reach has shrunk to nothing, and a map cannot draw one.
            kept = [at for at in range(len(self.classes)) if edges[at] < edges[at + 1]]
            return {
                "column": self.column,
                "scheme": [edges[kept[0]], *(edges[at + 1] for at in kept)],
                "cmap": ListedColormap([self.classes[at].color for at in kept]),
            }
        if features is None:
            raise ValueError(
                "a style by category needs the table to be drawn: options(features)"
            )
        named = {_as_text(each.value): each.color for each in self.classes}
        present = categorical_colors(features[self.column].to_numpy(), "tab10")[0]
        return {
            "column": self.column,
            "scheme": "categorical",
            "cmap": ListedColormap(
                [named.get(_as_text(value), MISSING_COLOR) for value in present]
            ),
        }


def _as_text(value: Any) -> str:
    """Return a value as a file writes it, so that 1, 1.0 and "1" are the same category.

    Args:
        value: The value.

    Returns:
        The text.
    """
    if isinstance(value, bool):
        return str(value).lower()
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.15g}"


def _label_of(style: LayerStyle, each: StyleClass) -> str:
    """Return what a key calls a class.

    Args:
        style: The style it is of.
        each: The class.

    Returns:
        Its label, or what it stands for when it has none.
    """
    if each.label or style.column is None:
        return each.label or style.name
    if style.is_categorical:
        return _as_text(each.value)
    return f"{each.low:g} – {each.high:g}"


def _number(text: Any) -> float:
    """Return a number a file holds.

    Args:
        text: The text.

    Raises:
        ValueError: when it is not a finite number.
    """
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"{text!r} is not a finite number")
    return number


# ------------------------------------------------------------------------------------------------------------ reading


@dataclass
class _Tag:
    """One element of a file: its name without a prefix, in lower case, and what it holds."""

    name: str
    options: dict[str, str] = field(default_factory=dict)
    children: list["_Tag"] = field(default_factory=list)
    text: str = ""

    def all(self, *names: str) -> Iterator["_Tag"]:
        """Yield every element below this one with one of these names, in order."""
        for child in self.children:
            if child.name in names:
                yield child
            yield from child.all(*names)

    def first(self, *names: str) -> "_Tag | None":
        """Return the first of them, or `None`."""
        return next(self.all(*names), None)

    def words(self) -> str:
        """Return all the text in this element."""
        return (self.text + "".join(child.words() for child in self.children)).strip()


class _Tags(HTMLParser):
    """Builds the elements of a file into a tree."""

    def __init__(self) -> None:
        """Start with an empty tree."""
        super().__init__(convert_charrefs=True)
        self.root = _Tag("")
        self._open = [self.root]

    def handle_startendtag(self, tag: str, attrs: Any) -> None:
        """Add an element that holds nothing."""
        name = tag.rpartition(":")[2]
        held = {key: value or "" for key, value in attrs}
        self._open[-1].children.append(_Tag(name, held))

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        """Add an element, and put what follows into it."""
        self.handle_startendtag(tag, attrs)
        self._open.append(self._open[-1].children[-1])

    def handle_endtag(self, tag: str) -> None:
        """Close an element."""
        name = tag.rpartition(":")[2]
        for depth in range(len(self._open) - 1, 0, -1):
            if self._open[depth].name == name:
                del self._open[depth:]
                return

    def handle_data(self, data: str) -> None:
        """Keep text."""
        self._open[-1].text += data


# ---------------------------------------------------------------------------------------------------------------- SLD


def _sld_rule(style: LayerStyle, each: StyleClass, last: bool) -> str:
    """Write one class as an SLD rule.

    Args:
        style: The style it is of.
        each: The class.
        last: Whether it is the last, whose range takes in its upper end.
    """
    column = escape(style.column or "")

    def test(name: str, value: Any) -> str:
        """Write one comparison."""
        return (
            f"<ogc:PropertyIs{name}><ogc:PropertyName>{column}</ogc:PropertyName>"
            f"<ogc:Literal>{escape(_as_text(value))}</ogc:Literal></ogc:PropertyIs{name}>"
        )

    chosen = ""
    if style.column is not None:
        if style.is_categorical:
            chosen = test("EqualTo", each.value)
        else:
            upper = "LessThanOrEqualTo" if last else "LessThan"
            ends = (("GreaterThanOrEqualTo", each.low), (upper, each.high))
            tests = [test(name, end) for name, end in ends if math.isfinite(end or 0)]
            chosen = "".join(tests)
            if len(tests) > 1:
                chosen = f"<ogc:And>{chosen}</ogc:And>"
        chosen = (
            f'<ogc:Filter xmlns:ogc="http://www.opengis.net/ogc">{chosen}</ogc:Filter>'
        )
    title = escape(_label_of(style, each))

    def parameters(kind: str, **values: Any) -> str:
        """Write a fill or a stroke."""
        held = "".join(
            f'<se:SvgParameter name="{name.replace("_", "-")}">{value}</se:SvgParameter>'
            for name, value in values.items()
        )
        return f"<se:{kind}>{held}</se:{kind}>"

    clear = f"{style.opacity:g}"
    fill = parameters("Fill", fill=each.color, fill_opacity=clear)
    outline = (
        parameters(
            "Stroke", stroke=style.outline_color, stroke_width=f"{style.width:g}"
        )
        if style.outline_color
        else ""
    )
    if style.shape == "polygon":
        drawn = f"<se:PolygonSymbolizer>{fill}{outline}</se:PolygonSymbolizer>"
    elif style.shape == "line":
        stroke = parameters(
            "Stroke",
            stroke=each.color,
            stroke_width=f"{style.width:g}",
            stroke_opacity=clear,
        )
        drawn = f"<se:LineSymbolizer>{stroke}</se:LineSymbolizer>"
    else:
        mark = f"<se:Mark><se:WellKnownName>circle</se:WellKnownName>{fill}{outline}</se:Mark>"
        size = f"<se:Size>{style.size:g}</se:Size>"
        drawn = f"<se:PointSymbolizer><se:Graphic>{mark}{size}</se:Graphic></se:PointSymbolizer>"
    return (
        f"        <se:Rule>\n          <se:Name>{title}</se:Name>\n"
        f"          <se:Description><se:Title>{title}</se:Title></se:Description>\n"
        + (f"          {chosen}\n" if chosen else "")
        + f"          {drawn}\n        </se:Rule>"
    )


def _write_sld(style: LayerStyle) -> str:
    """Write a style as SLD 1.1.0.

    Args:
        style: The style.

    Returns:
        The file's text.
    """
    last = len(style.classes) - 1
    rules = "\n".join(
        _sld_rule(style, each, index == last)
        for index, each in enumerate(style.classes)
    )
    name = escape(style.name)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<StyledLayerDescriptor version="1.1.0" xmlns="http://www.opengis.net/sld" xmlns:se="http://www.opengis.net/se"
    xmlns:ogc="http://www.opengis.net/ogc" xmlns:xlink="http://www.w3.org/1999/xlink"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xsi:schemaLocation="http://www.opengis.net/sld http://schemas.opengis.net/sld/1.1.0/StyledLayerDescriptor.xsd">
  <NamedLayer>
    <se:Name>{name}</se:Name>
    <UserStyle>
      <se:Name>{name}</se:Name>
      <se:FeatureTypeStyle>
{rules}
      </se:FeatureTypeStyle>
    </UserStyle>
  </NamedLayer>
</StyledLayerDescriptor>
"""


def _sld_class(rule: _Tag, color: str) -> tuple[str | None, StyleClass]:
    """Read what one SLD rule is about.

    Args:
        rule: The rule.
        color: The colour it draws in.

    Returns:
        The column, `None` for a rule about every feature, and the class.

    Raises:
        ValueError: when the rule is not one value or one range of one column.
    """
    title = rule.first("title") or rule.first("name")
    label = title.words() if title else ""
    asked = rule.first("filter")
    if asked is None:
        return None, StyleClass(color, label)
    refusal = ValueError(
        f"the rule {label!r} is not one value or one range of one column"
    )
    if asked.first("or", "not", "function", "propertyislike", "propertyisnull"):
        raise refusal
    held: dict[str, Any] = {}
    columns = set()
    both = asked.first("and")
    for test in (asked if both is None else both).children:
        named = test.first("propertyname")
        literals = [each.words() for each in test.all("literal")]
        if named is None or not literals:
            raise refusal
        columns.add(named.words())
        if test.name == "propertyisequalto":
            held["value"] = literals[0]
        elif test.name.startswith("propertyisgreaterthan"):
            held["low"] = _number(literals[0])
        elif test.name.startswith("propertyislessthan"):
            held["high"] = _number(literals[0])
        elif test.name == "propertyisbetween" and len(literals) == 2:
            held["low"], held["high"] = map(_number, literals)
        else:
            raise refusal
    ends = held.keys() & {"low", "high"}
    if len(columns) != 1 or (ends if "value" in held else not ends):
        raise refusal
    if ends:
        held = {"low": -math.inf, "high": math.inf, **held}
    return columns.pop(), StyleClass(color, label, **held)


def _read_sld(root: _Tag, name: str) -> LayerStyle:
    """Read the features' style in an SLD file.

    Args:
        root: The file's elements.
        name: The file's name, for the messages.

    Returns:
        The style.

    Raises:
        ValueError: when the file styles no features by one column.
    """
    kinds = {f"{shape}symbolizer": shape for shape in _SHAPES}
    drawn = [(rule, rule.first(*kinds)) for rule in root.all("rule")]
    # A rule without a filter beside rules that have one draws something over all of them, such as their outlines.
    ruled = any(rule.first("filter") for rule, symbol in drawn if symbol)
    columns, classes = set(), []
    style: LayerStyle | None = None
    for rule, symbol in drawn:
        if symbol is None or (ruled and rule.first("filter") is None):
            continue
        paint = {}
        for each in symbol.all("svgparameter", "cssparameter"):
            if each.first("function"):
                raise ValueError(f"{name} works out a colour or a size with a function")
            paint[each.options.get("name", "")] = each.words()
        shape = kinds[symbol.name]
        color = paint.get("stroke" if shape == "line" else "fill")
        column, one = _sld_class(rule, hex_color(color or _NO_COLOR))
        columns.add(column)
        classes.append(one)
        if style is None:
            clear = "stroke-opacity" if shape == "line" else "fill-opacity"
            size = symbol.first("size")
            called = root.first("name")
            outline = paint.get("stroke") if shape != "line" else None
            style = LayerStyle(
                shape,
                (one,),
                opacity=float(paint.get(clear, 1)),
                outline_color=None if outline is None else hex_color(outline),
                width=float(paint.get("stroke-width", 1)),
                size=float(size.words()) if size else 8.0,
                name=called.words() if called else "layer",
            )
    if style is None:
        raise ValueError(f"{name} holds no style for points, lines or polygons")
    return _joined(style, columns, classes, name)


def _joined(
    style: LayerStyle,
    columns: set[str | None],
    classes: Sequence[StyleClass],
    name: str,
) -> LayerStyle:
    """Put the classes of a file into one style.

    Args:
        style: What the classes share.
        columns: The columns the rules are about.
        classes: The classes.
        name: The file's name, for the message.

    Raises:
        ValueError: when the rules are about different columns, or mix values and ranges.
    """
    ranges = {each.low is None for each in classes}
    if len(columns) != 1 or len(ranges) != 1:
        raise ValueError(f"{name} has rules that are not all about one column")
    if None in columns:
        classes = classes[:1]
    elif False in ranges:
        classes = sorted(classes, key=lambda each: (each.low, each.high))
    return replace(style, classes=tuple(classes), column=next(iter(columns)))


def hex_color(color: str) -> str:
    """Return a colour as `#rrggbb`.

    Args:
        color: Any spelling matplotlib reads, or red, green and blue up to 255 with commas between.

    Raises:
        ValueError: when it is no colour.
    """
    from matplotlib.colors import to_hex

    if "," in color:
        red, green, blue = (_number(each) / 255 for each in color.split(",")[:3])
        return to_hex((red, green, blue))
    return to_hex(re.sub("^0x", "#", color))


# ---------------------------------------------------------------------------------------------------------------- QML

#: The symbol QGIS draws each shape with, and how it numbers them.
_QML_SYMBOLS = {
    "point": ("marker", "SimpleMarker", 0),
    "line": ("line", "SimpleLine", 1),
    "polygon": ("fill", "SimpleFill", 2),
}


def _qml_color(color: str, opacity: float = 1.0) -> str:
    """Write a colour as QGIS does.

    Args:
        color: The colour, as `#rrggbb`.
        opacity: From 0 to 1.
    """
    red, green, blue = (int(color[at : at + 2], 16) for at in (1, 3, 5))
    return f"{red},{green},{blue},{round(opacity * 255)}"


def _qml_symbol(style: LayerStyle, each: StyleClass, index: int) -> str:
    """Write one class's symbol.

    Args:
        style: The style it is of.
        each: The class.
        index: Its place, which is its name.
    """
    kind, drawing, _ = _QML_SYMBOLS[style.shape]
    if style.shape == "line":
        held = {
            "line_color": _qml_color(each.color, style.opacity),
            "line_style": "solid",
            "line_width": f"{style.width:g}",
            "line_width_unit": "Pixel",
        }
    else:
        held = {
            "color": _qml_color(each.color, style.opacity),
            "style": "solid",
            "outline_color": _qml_color(style.outline_color or "#000000"),
            "outline_style": "solid" if style.outline_color else "no",
            "outline_width": f"{style.width:g}",
            "outline_width_unit": "Pixel",
        }
        if style.shape == "point":
            held |= {"name": "circle", "size": f"{style.size:g}", "size_unit": "Pixel"}
    options = "".join(
        f'\n            <Option name="{name}" type="QString" value="{escape(value)}"/>'
        for name, value in held.items()
    )
    return f"""      <symbol type="{kind}" name="{index}" alpha="1" clip_to_extent="1" force_rhr="0">
        <layer class="{drawing}" pass="0" locked="0" enabled="1">
          <Option type="Map">{options}
          </Option>
        </layer>
      </symbol>"""


def _write_qml(style: LayerStyle) -> str:
    """Write a style as QML.

    Args:
        style: The style.

    Returns:
        The file's text.
    """
    shared = 'forceraster="0" symbollevels="0" enableorderby="0"'
    column = escape(style.column or "")
    listed = ""
    if style.column is None:
        head = f'type="singleSymbol" {shared}'
    elif style.is_categorical:
        head = f'type="categorizedSymbol" attr="{column}" {shared}'
        rows = "".join(
            f'\n      <category render="true" symbol="{index}" value="{escape(_as_text(each.value))}" '
            f'type="{"string" if isinstance(each.value, str) else "double"}" '
            f'label="{escape(_label_of(style, each))}"/>'
            for index, each in enumerate(style.classes)
        )
        listed = f"    <categories>{rows}\n    </categories>\n"
    else:
        head = f'type="graduatedSymbol" attr="{column}" graduatedMethod="GraduatedColor" {shared}'
        rows = "".join(
            f'\n      <range render="true" symbol="{index}" lower="{each.low!r}" upper="{each.high!r}" '
            f'label="{escape(_label_of(style, each))}"/>'
            for index, each in enumerate(style.classes)
        )
        listed = f"    <ranges>{rows}\n    </ranges>\n"
    symbols = "\n".join(
        _qml_symbol(style, each, index) for index, each in enumerate(style.classes)
    )
    return f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28.0" styleCategories="Symbology">
  <renderer-v2 {head}>
{listed}    <symbols>
{symbols}
    </symbols>
  </renderer-v2>
  <blendMode>0</blendMode>
  <featureBlendMode>0</featureBlendMode>
  <layerGeometryType>{_QML_SYMBOLS[style.shape][2]}</layerGeometryType>
</qgis>
"""


def _qml_paint(symbol: _Tag) -> dict[str, str]:
    """Return the settings of a symbol's lowest layer, in either of the two ways QGIS has written them.

    Args:
        symbol: The symbol.
    """
    drawn = symbol.first("layer")
    if drawn is None:
        return {}
    held = {
        each.options["k"]: each.options.get("v", "")
        for each in drawn.all("prop")
        if "k" in each.options
    }
    for each in drawn.all("option"):
        if "name" in each.options and "value" in each.options:
            held[each.options["name"]] = each.options["value"]
    return held


def _qml_length(paint: dict[str, str], name: str, default: float) -> float:
    """Return a length in pixels.

    Args:
        paint: The symbol's settings.
        name: The setting.
        default: What it is when the file does not say, in pixels.
    """
    if name not in paint:
        return default
    unit = paint.get(f"{name}_unit", "MM").lower()
    return round(float(paint[name]) * _PIXELS.get(unit, _PIXELS["mm"]), 3)


def _qml_value(category: _Tag) -> Any:
    """Return the value a category stands for, as the kind of value the file says it is.

    Args:
        category: The category.
    """
    text = category.options.get("value", "")
    kind = category.options.get("type", "string").lower()
    if kind in {"long", "integer", "int", "longlong", "ulonglong"}:
        return int(text)
    return float(text) if kind == "double" else text


def _read_qml(root: _Tag, name: str) -> LayerStyle:
    """Read the features' style in a QML file.

    Args:
        root: The file's elements.
        name: The file's name, for the messages.

    Returns:
        The style.

    Raises:
        ValueError: when the file does not draw features by one symbol, by category or by range.
    """
    renderer = root.first("renderer-v2")
    kind = "" if renderer is None else renderer.options.get("type", "")
    if renderer is None or kind not in {
        "singleSymbol",
        "categorizedSymbol",
        "graduatedSymbol",
    }:
        raise ValueError(
            f"{name} draws its features in a way that is not one symbol, categories or ranges"
            + (f": {kind}" if kind else "")
        )
    held = renderer.first("symbols") or _Tag("")
    symbols = {
        each.options.get("name", ""): each
        for each in held.children
        if each.name == "symbol"
    }
    shapes = {each: shape for shape, (each, *_) in _QML_SYMBOLS.items()}
    first = next(iter(symbols.values()), None)
    if first is None or first.options.get("type") not in shapes:
        raise ValueError(f"{name} holds no symbol for points, lines or polygons")
    shape = shapes[first.options["type"]]
    main = "line_color" if shape == "line" else "color"

    def color_of(symbol: str) -> str:
        """Return the colour of one of the symbols."""
        tag = symbols.get(symbol)
        return hex_color((_qml_paint(tag) if tag else {}).get(main, _NO_COLOR))

    # An expression is written the same way as a column, which has quotes around it or not.
    column = renderer.options.get("attr", "")
    quoted = re.fullmatch(r'"([^"]+)"', column)
    column = quoted[1] if quoted else column
    if kind == "categorizedSymbol":
        # The one with no value stands for all the others, which a style here has no class for.
        classes = [
            StyleClass(
                color_of(each.options.get("symbol", "")),
                each.options.get("label", ""),
                value=_qml_value(each),
            )
            for each in renderer.all("category")
            if each.options.get("value", "") != ""
        ]
    elif kind == "graduatedSymbol":
        classes = [
            StyleClass(
                color_of(each.options.get("symbol", "")),
                each.options.get("label", ""),
                low=float(each.options["lower"]),
                high=float(each.options["upper"]),
            )
            for each in renderer.all("range")
        ]
    else:
        classes = [StyleClass(color_of(first.options.get("name", "")))]
    if not classes:
        raise ValueError(f"{name} names no class with a colour")
    paint = _qml_paint(first)
    lined = shape != "line" and paint.get("outline_style", "solid") != "no"
    channels = paint.get(main, "").split(",")
    clear = _number(channels[3]) / 255 if len(channels) > 3 else 1.0
    width = "line_width" if shape == "line" else "outline_width"
    style = LayerStyle(
        shape,
        tuple(classes[:1]),
        opacity=round(float(first.options.get("alpha", 1)) * clear, 2),
        outline_color=(
            hex_color(paint["outline_color"])
            if lined and "outline_color" in paint
            else None
        ),
        width=_qml_length(paint, width, 1.0),
        size=_qml_length(paint, "size", 8.0),
        name=Path(name).stem,
    )
    return _joined(style, {column if kind != "singleSymbol" else None}, classes, name)


# ------------------------------------------------------------------------------------------------------------ formats


@dataclass(frozen=True)
class _Format:
    """How one kind of file is written and read."""

    written: Callable[[LayerStyle], str]
    read: Callable[[_Tag, str], LayerStyle]


_FORMATS = {
    ".sld": _Format(_write_sld, _read_sld),
    ".qml": _Format(_write_qml, _read_qml),
}


def _format_of(path: Path) -> _Format:
    """Return the format a file's name asks for.

    Args:
        path: The file.

    Raises:
        ValueError: when it is neither.
    """
    form = _FORMATS.get(path.suffix.lower())
    if form is None:
        raise ValueError(
            f"a style file ends in {' or '.join(_FORMATS)}; got {path.name!r}"
        )
    return form
