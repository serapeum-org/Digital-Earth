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

import numpy as np
from loguru import logger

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
        """Refuse a style that says nothing, and hold its numbers as Python's own."""
        if self.shape not in _SHAPES:
            raise ValueError(f"shape is one of {list(_SHAPES)}; got {self.shape!r}")
        if not self.classes:
            raise ValueError("a style needs one or more classes")
        plain = tuple(
            replace(
                each,
                value=_plain(each.value),
                low=None if each.low is None else float(each.low),
                high=None if each.high is None else float(each.high),
            )
            for each in self.classes
        )
        object.__setattr__(self, "classes", plain)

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
            ValueError: when the scale is a continuous ramp, which neither format has for features, or when there is not
                one colour for each class.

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
            parts = [{"value": value} for value in scale.categories]
        elif scale.is_classified:
            parts = [{"low": low, "high": high} for low, high in scale.class_ranges()]
        else:
            raise ValueError(
                f"the colours follow {column!r} without steps, and a style file has classes only; draw the layer with "
                "scheme= first"
            )
        if len(parts) != len(colors):
            raise ValueError(
                f"{column!r} has {len(parts)} classes and {len(colors)} colours"
            )
        classes = [
            StyleClass(hex_color(color), **part) for part, color in zip(parts, colors)
        ]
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
        reader.feed(_text_of(source))
        reader.close()
        return form.read(reader.root, source.name)

    def _one_value(self, value: float) -> dict[str, Any]:
        """Return the options for data that is one value, on the limit between two ranges without an end.

        Args:
            value: The value.

        Returns:
            The colour of the range that takes the value in, over a span around it.
        """
        from matplotlib.colors import ListedColormap

        colors = [
            each.color
            for each in self.classes
            if each.low is not None and each.low <= value
        ]
        return {
            "column": self.column,
            "scheme": [value - 1, value + 1],
            "cmap": ListedColormap([colors[-1]]),
        }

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
            if not kept:
                return self._one_value(edges[0])
            return {
                "column": self.column,
                "scheme": [edges[kept[0]], *(edges[at + 1] for at in kept)],
                "cmap": ListedColormap([self.classes[at].color for at in kept]),
            }
        if features is None:
            raise ValueError(
                "a style by category needs the table to be drawn: options(features)"
            )
        present = categorical_colors(features[self.column].to_numpy(), "tab10")[0]
        return {
            "column": self.column,
            "scheme": "categorical",
            "cmap": ListedColormap(
                [_color_of(value, self.classes) for value in present]
            ),
        }


def _as_text(value: Any) -> str:
    """Return a value as a file writes it.

    Text is written as it is: a code such as `"0363"` is not the number 363. A number is written with every digit it
    has, because the smallest value of the data is often where the first range starts.

    Args:
        value: The value.

    Returns:
        The text.

    Examples:
        - A whole number has no decimals, and a code keeps its zeros:
            ```python
            >>> from digitalearth.base.stylefiles import _as_text
            >>> _as_text(3.0), _as_text(0.1 + 0.2), _as_text("0363"), _as_text(True)
            ('3', '0.30000000000000004', '0363', 'true')

            ```
    """
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    # A date the way the web tier writes one: 2026-12-24T00:00:00.
    return str(value.isoformat() if hasattr(value, "isoformat") else value)


def _plain(value: Any) -> Any:
    """Return a NumPy value as Python's own.

    Args:
        value: The value.
    """
    if isinstance(value, np.datetime64):
        from pandas import Timestamp

        return Timestamp(value)
    return value.item() if hasattr(value, "item") else value


def _color_of(value: Any, classes: Sequence[StyleClass]) -> str:
    """Return the colour a style by category gives a value of the data.

    Args:
        value: The value.
        classes: The style's classes.

    Returns:
        The colour of the class with that very text. A file may write the number 1 as `1.0` or as text, so the class
        with the same number is looked for next. The colour of missing data when there is neither.
    """
    text = _as_text(_plain(value))
    for each in classes:
        if _as_text(each.value) == text:
            return each.color
    for each in classes:
        try:
            if float(_as_text(each.value)) == float(text):
                return each.color
        except ValueError:
            continue
    return MISSING_COLOR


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


def _text_of(path: Path) -> str:
    """Return the text of a style file, in the encoding its first line names.

    Args:
        path: The file.

    Raises:
        ValueError: when it is not in that encoding, or nobody knows the encoding.
    """
    held = path.read_bytes()
    named = re.search(rb"""<\?xml[^>]*encoding=["']([\w.-]+)["']""", held[:200])
    encoding = named[1].decode("ascii") if named else "utf-8"
    if encoding.lower().replace("-", "") == "utf8":
        encoding = "utf-8-sig"
    try:
        return held.decode(encoding)
    except (LookupError, UnicodeDecodeError) as error:
        raise ValueError(f"{path.name} cannot be read as {encoding}: {error}") from None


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


def _sld_test(column: str, name: str, value: Any) -> str:
    """Write one comparison of a filter.

    Args:
        column: The column.
        name: What is asked of it, such as `LessThan`.
        value: The value it is compared with.
    """
    return (
        f"<ogc:PropertyIs{name}><ogc:PropertyName>{escape(column)}</ogc:PropertyName>"
        f"<ogc:Literal>{escape(_as_text(value))}</ogc:Literal></ogc:PropertyIs{name}>"
    )


def _sld_filter(column: str, each: StyleClass, last: bool) -> str:
    """Write which features a class is for.

    Args:
        column: The column.
        each: The class.
        last: Whether it is the last, whose range takes in its upper end.
    """
    if each.low is None:
        chosen = _sld_test(column, "EqualTo", each.value)
    else:
        upper = "LessThanOrEqualTo" if last else "LessThan"
        ends = (("GreaterThanOrEqualTo", each.low), (upper, each.high))
        tests = [
            _sld_test(column, name, end)
            for name, end in ends
            if end is not None and math.isfinite(end)
        ]
        chosen = "".join(tests)
        if len(tests) > 1:
            chosen = f"<ogc:And>{chosen}</ogc:And>"
    return f'<ogc:Filter xmlns:ogc="http://www.opengis.net/ogc">{chosen}</ogc:Filter>'


def _sld_paint(kind: str, **values: Any) -> str:
    """Write a fill or a stroke.

    Args:
        kind: `Fill` or `Stroke`.
        **values: Its settings, with `_` where SLD has `-`.
    """
    held = "".join(
        f'<se:SvgParameter name="{name.replace("_", "-")}">{value}</se:SvgParameter>'
        for name, value in values.items()
    )
    return f"<se:{kind}>{held}</se:{kind}>"


def _sld_symbol(style: LayerStyle, color: str) -> str:
    """Write what a class is drawn with.

    Args:
        style: The style it is of.
        color: Its colour.
    """
    clear, width = f"{style.opacity:g}", f"{style.width:g}"
    if style.shape == "line":
        stroke = _sld_paint(
            "Stroke", stroke=color, stroke_width=width, stroke_opacity=clear
        )
        return f"<se:LineSymbolizer>{stroke}</se:LineSymbolizer>"
    paint = _sld_paint("Fill", fill=color, fill_opacity=clear)
    if style.outline_color:
        paint += _sld_paint("Stroke", stroke=style.outline_color, stroke_width=width)
    if style.shape == "polygon":
        return f"<se:PolygonSymbolizer>{paint}</se:PolygonSymbolizer>"
    mark = f"<se:Mark><se:WellKnownName>circle</se:WellKnownName>{paint}</se:Mark>"
    size = f"<se:Size>{style.size:g}</se:Size>"
    return f"<se:PointSymbolizer><se:Graphic>{mark}{size}</se:Graphic></se:PointSymbolizer>"


def _sld_rule(style: LayerStyle, each: StyleClass, last: bool) -> str:
    """Write one class as an SLD rule.

    Args:
        style: The style it is of.
        each: The class.
        last: Whether it is the last, whose range takes in its upper end.
    """
    title = escape(_label_of(style, each))
    lines = [
        f"<se:Name>{title}</se:Name>",
        f"<se:Description><se:Title>{title}</se:Title></se:Description>",
    ]
    if style.column is not None:
        lines.append(_sld_filter(style.column, each, last))
    lines.append(_sld_symbol(style, each.color))
    held = "".join(f"          {line}\n" for line in lines)
    return f"        <se:Rule>\n{held}        </se:Rule>"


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


def _sld_asked(test: _Tag) -> tuple[str, dict[str, Any]] | None:
    """Read one comparison of a filter.

    Args:
        test: The comparison.

    Returns:
        The column, and the `value`, or the `low` or `high` end, it is compared with; `None` for any other question.
    """
    named = test.first("propertyname")
    literals = [each.words() for each in test.all("literal")]
    if named is None or not literals:
        return None
    first, last = literals[0], literals[-1]
    readers: dict[str, Callable[[], dict[str, Any]]] = {
        "propertyisequalto": lambda: {"value": first},
        "propertyisgreaterthan": lambda: {"low": _number(first)},
        "propertyisgreaterthanorequalto": lambda: {"low": _number(first)},
        "propertyislessthan": lambda: {"high": _number(first)},
        "propertyislessthanorequalto": lambda: {"high": _number(first)},
        "propertyisbetween": lambda: {"low": _number(first), "high": _number(last)},
    }
    read = readers.get(test.name)
    return None if read is None else (named.words(), read())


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
    worked = asked.first("or", "not", "function")
    tests = [_sld_asked(each) for each in (asked.first("and") or asked).children]
    columns = {each[0] for each in tests if each}
    held = {name: end for each in tests if each for name, end in each[1].items()}
    one = held.keys() == {"value"} or (held and held.keys() <= {"low", "high"})
    if worked or None in tests or len(columns) != 1 or not one:
        raise ValueError(
            f"the rule {label!r} is not one value or one range of one column"
        )
    if "value" not in held:
        held = {"low": -math.inf, "high": math.inf, **held}
    return columns.pop(), StyleClass(color, label, **held)


def _sld_settings(symbol: _Tag, name: str) -> dict[str, str]:
    """Return the settings of a rule's symbol, in the spelling of both versions of SLD.

    Args:
        symbol: The symbol.
        name: The file's name, for the message.

    Raises:
        ValueError: when one is worked out by a function.
    """
    held = list(symbol.all("svgparameter", "cssparameter"))
    if any(each.first("function") for each in held):
        raise ValueError(f"{name} works out a colour or a size with a function")
    return {each.options.get("name", ""): each.words() for each in held}


def _sld_look(
    shape: str, symbol: _Tag, paint: dict[str, str], called: _Tag | None
) -> LayerStyle:
    """Read what the classes of a file share, from the first of them.

    Args:
        shape: What the features are.
        symbol: The first rule's symbol.
        paint: Its settings.
        called: The element with the layer's name.

    Returns:
        A style, whose class is still to be put in.
    """
    line = shape == "line"
    outline = None if line else paint.get("stroke")
    size = symbol.first("size")
    return LayerStyle(
        shape,
        (StyleClass(_NO_COLOR),),
        opacity=float(paint.get("stroke-opacity" if line else "fill-opacity", 1)),
        outline_color=None if outline is None else hex_color(outline),
        width=float(paint.get("stroke-width", 1)),
        size=float(size.words()) if size else 8.0,
        name=called.words() if called else "layer",
    )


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
    rules = [(rule, symbol) for rule, symbol in drawn if symbol is not None]
    # A rule without a filter beside rules that have one draws something over all of them, such as their outlines.
    chosen = [each for each in rules if each[0].first("filter")] or rules
    if not chosen:
        raise ValueError(f"{name} holds no style for points, lines or polygons")
    columns, classes = set(), []
    for rule, symbol in chosen:
        paint = _sld_settings(symbol, name)
        color = paint.get("stroke" if kinds[symbol.name] == "line" else "fill")
        column, one = _sld_class(rule, hex_color(color or _NO_COLOR))
        columns.add(column)
        classes.append(one)
    first = chosen[0][1]
    look = _sld_look(
        kinds[first.name], first, _sld_settings(first, name), root.first("name")
    )
    return _joined(look, columns, classes, name)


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
    return LayerStyle(
        shape=style.shape,
        classes=tuple(classes),
        column=next(iter(columns)),
        opacity=style.opacity,
        outline_color=style.outline_color,
        width=style.width,
        size=style.size,
        name=style.name,
    )


def hex_color(color: str) -> str:
    """Return a colour as `#rrggbb`.

    Args:
        color: Any spelling matplotlib reads, or red, green and blue up to 255 with commas between, which may stand in
            CSS's `rgb()`.

    Raises:
        ValueError: when it is no colour, or in another spelling, such as `hsl()`.

    Examples:
        - The ways a map, a browser and a style file write red:
            ```python
            >>> from digitalearth.base.stylefiles import hex_color
            >>> [hex_color(red) for red in ("red", "#F00", "255,0,0,255", "rgb(255, 0, 0)", "rgba(255,0,0,0.5)")]
            ['#ff0000', '#ff0000', '#ff0000', '#ff0000', '#ff0000']

            ```
    """
    from matplotlib.colors import to_hex

    text = re.sub(r"^rgba?\((.*)\)$", r"\1", color.strip())
    try:
        if "," in text:
            red, green, blue = (_number(each) / 255 for each in text.split(",")[:3])
            return to_hex((red, green, blue))
        return to_hex(re.sub("^0x", "#", text))
    except ValueError:
        raise ValueError(f"{color!r} is not a colour a style file can hold") from None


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


def _qml_type(value: Any) -> str:
    """Return what QGIS calls the kind of value a category stands for.

    Args:
        value: The value.
    """
    kinds = ((bool, "bool"), (int, "long"), (float, "double"))
    return next((name for kind, name in kinds if isinstance(value, kind)), "string")


def _write_qml(style: LayerStyle) -> str:
    """Write a style as QML.

    Args:
        style: The style.

    Returns:
        The file's text. Without a class for empty text: a category with no value is QGIS's way to say all other values.
    """
    named = tuple(each for each in style.classes if each.value != "")
    if named and len(named) < len(style.classes):
        logger.warning(
            "the class of {!r} for empty text is left out: a QML file has no way to say it",
            style.column,
        )
        style = replace(style, classes=named)
    shared = 'forceraster="0" symbollevels="0" enableorderby="0"'
    column = escape(style.column or "")
    listed = ""
    if style.column is None:
        head = f'type="singleSymbol" {shared}'
    elif style.is_categorical:
        head = f'type="categorizedSymbol" attr="{column}" {shared}'
        rows = "".join(
            f'\n      <category render="true" symbol="{index}" value="{escape(_as_text(each.value))}" '
            f'type="{_qml_type(each.value)}" '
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


def _qml_value(category: dict[str, str]) -> Any:
    """Return the value a category stands for, as the kind of value the file says it is.

    Args:
        category: The category's settings.
    """
    text = category.get("value", "")
    kind = category.get("type", "string").lower()
    if kind in {"bool", "boolean"}:
        return text.lower() in {"true", "1"}
    if kind in {"long", "integer", "int", "longlong", "ulonglong"}:
        return int(text)
    return float(text) if kind == "double" else text


#: The ways of drawing features a style here has a place for.
_QML_KINDS = ("singleSymbol", "categorizedSymbol", "graduatedSymbol")


def _qml_classes(renderer: _Tag, colors: dict[str, str]) -> list[StyleClass]:
    """Read the classes of a file.

    Args:
        renderer: How the file draws its features.
        colors: The colour of each symbol, by its name.
    """
    kind = renderer.options["type"]
    if kind == "singleSymbol":
        return [StyleClass(next(iter(colors.values())))]
    # The category with no value stands for all the others, which a style here has no class for.
    listed = [
        each.options
        for each in renderer.all("category" if kind == _QML_KINDS[1] else "range")
        if each.options.get("value") != ""
    ]
    return [
        StyleClass(
            colors.get(held.get("symbol", ""), _NO_COLOR),
            held.get("label", ""),
            **(
                {"value": _qml_value(held)}
                if kind == _QML_KINDS[1]
                else {"low": float(held["lower"]), "high": float(held["upper"])}
            ),
        )
        for held in listed
    ]


def _qml_look(shape: str, symbol: _Tag, name: str) -> LayerStyle:
    """Read what the classes of a file share, from the first of its symbols.

    Args:
        shape: What the features are.
        symbol: The symbol.
        name: What to call the style.

    Returns:
        A style, whose class is still to be put in.
    """
    paint = _qml_paint(symbol)
    line = shape == "line"
    lined = not line and paint.get("outline_style", "solid") != "no"
    outline = paint.get("outline_color") if lined else None
    channels = paint.get("line_color" if line else "color", "").split(",")
    clear = _number(channels[3]) / 255 if len(channels) > 3 else 1.0
    return LayerStyle(
        shape,
        (StyleClass(_NO_COLOR),),
        opacity=round(float(symbol.options.get("alpha", 1)) * clear, 2),
        outline_color=None if outline is None else hex_color(outline),
        width=_qml_length(paint, "line_width" if line else "outline_width", 1.0),
        size=_qml_length(paint, "size", 8.0),
        name=name,
    )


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
    if renderer is None or kind not in _QML_KINDS:
        raise ValueError(
            f"{name} draws its features in a way that is not one symbol, categories or ranges"
            + (f": {kind}" if kind else "")
        )
    held = renderer.first("symbols") or _Tag("")
    symbols = [each for each in held.children if each.name == "symbol"]
    shapes = {each: shape for shape, (each, *_) in _QML_SYMBOLS.items()}
    if not symbols or symbols[0].options.get("type") not in shapes:
        raise ValueError(f"{name} holds no symbol for points, lines or polygons")
    shape = shapes[symbols[0].options["type"]]
    main = "line_color" if shape == "line" else "color"
    colors = {
        each.options.get("name", ""): hex_color(_qml_paint(each).get(main, _NO_COLOR))
        for each in symbols
    }
    classes = _qml_classes(renderer, colors)
    if not classes:
        raise ValueError(f"{name} names no class with a colour")
    # A column is written as an expression, with quotes around it or without.
    column = re.sub(r'^"([^"]+)"$', r"\1", renderer.options.get("attr", ""))
    look = _qml_look(shape, symbols[0], Path(name).stem)
    return _joined(look, {None if kind == _QML_KINDS[0] else column}, classes, name)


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
