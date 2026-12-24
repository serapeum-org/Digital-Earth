"""Styles written for other mapping programs, and read from them."""

import math

import numpy as np
import pandas as pd
import pytest

from digitalearth.base.spec import Scale
from digitalearth.base.stylefiles import LayerStyle, StyleClass, hex_color

RANGES = LayerStyle(
    "polygon",
    (
        StyleClass("#112233", "a < b & c", low=0.0, high=1.5),
        StyleClass("#445566", low=1.5, high=9.0),
    ),
    column="flow rate",
    opacity=0.5,
    outline_color="#ffffff",
    width=2.0,
    name="Rivers & lakes",
)
CATEGORIES = LayerStyle(
    "point",
    (StyleClass("#112233", value="größe"), StyleClass("#445566", value="b")),
    column="use",
    size=11.0,
)
ONE = LayerStyle("line", (StyleClass("#aabbcc"),), width=3.0, opacity=0.8)

#: The way QGIS wrote a symbol's settings until 3.26.
OLD_QML = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.10.4-A Coruña">
 <renderer-v2 type="categorizedSymbol" attr="&quot;Name&quot;" symbollevels="0">
  <categories>
   <category render="true" symbol="0" value="Dam" label="Dam"/>
   <category render="true" symbol="1" value="3" label="three" type="long"/>
   <category render="true" symbol="2" value="" label="all others"/>
  </categories>
  <symbols>
   <symbol type="fill" name="0" alpha="0.5">
    <layer class="SimpleFill" pass="0"><prop k="color" v="27,54,212,255"/>
     <prop k="outline_color" v="159,159,159,255"/><prop k="outline_width" v="2"/>
     <prop k="outline_width_unit" v="MM"/></layer>
   </symbol>
   <symbol type="fill" name="1"><layer class="SimpleFill"><prop k="color" v="1,2,3,255"/></layer></symbol>
   <symbol type="fill" name="2"><layer class="SimpleFill"><prop k="color" v="9,9,9,255"/></layer></symbol>
  </symbols>
 </renderer-v2>
</qgis>"""

#: The shape of a well-known GeoServer example: SLD 1.0, ranges without ends, and a rule that outlines everything.
OLD_SLD = """<?xml version="1.0" encoding="ISO-8859-1"?>
<StyledLayerDescriptor version="1.0.0" xmlns="http://www.opengis.net/sld" xmlns:ogc="http://www.opengis.net/ogc">
 <NamedLayer><Name>population</Name><UserStyle><Title>States</Title><FeatureTypeStyle>
  <Rule><Title>&lt; 2M</Title><ogc:Filter><ogc:PropertyIsLessThan><ogc:PropertyName>PERSONS</ogc:PropertyName>
   <ogc:Literal>2000000</ogc:Literal></ogc:PropertyIsLessThan></ogc:Filter>
   <PolygonSymbolizer><Fill><CssParameter name="fill">#4DFF4D</CssParameter>
    <CssParameter name="fill-opacity">0.7</CssParameter></Fill></PolygonSymbolizer></Rule>
  <Rule><Title>&gt; 4M</Title><ogc:Filter><ogc:PropertyIsGreaterThan><ogc:PropertyName>PERSONS</ogc:PropertyName>
   <ogc:Literal>4000000</ogc:Literal></ogc:PropertyIsGreaterThan></ogc:Filter>
   <PolygonSymbolizer><Fill><CssParameter name="fill">#4D4DFF</CssParameter></Fill></PolygonSymbolizer></Rule>
  <Rule><Title>2M - 4M</Title><ogc:Filter><ogc:PropertyIsBetween><ogc:PropertyName>PERSONS</ogc:PropertyName>
   <ogc:LowerBoundary><ogc:Literal>2000000</ogc:Literal></ogc:LowerBoundary>
   <ogc:UpperBoundary><ogc:Literal>4000000</ogc:Literal></ogc:UpperBoundary></ogc:PropertyIsBetween></ogc:Filter>
   <PolygonSymbolizer><Fill><CssParameter name="fill">#FF4D4D</CssParameter></Fill></PolygonSymbolizer></Rule>
  <Rule><Title>Boundary</Title><LineSymbolizer><Stroke/></LineSymbolizer></Rule>
 </FeatureTypeStyle></UserStyle></NamedLayer></StyledLayerDescriptor>"""


def _look(style):
    """Return what a style draws, without the labels a file adds."""
    classes = [(c.color, c.value, c.low, c.high) for c in style.classes]
    look = (style.opacity, style.outline_color, style.width)
    size = style.size if style.shape == "point" else None
    return style.shape, style.column, classes, look, size


@pytest.mark.parametrize("ending", ["sld", "qml"])
@pytest.mark.parametrize(
    "style", [RANGES, CATEGORIES, ONE], ids=["ranges", "categories", "one colour"]
)
def test_a_style_comes_back_as_it_was(tmp_path, style, ending):
    """Through a file, with letters and signs that mean something in one."""
    again = LayerStyle.read(style.write(tmp_path / f"style.{ending}"))
    assert _look(again) == _look(style)


def test_a_class_without_a_label_is_named_for_what_it_stands_for(tmp_path):
    """A key with empty rows says nothing."""
    again = LayerStyle.read(RANGES.write(tmp_path / "style.sld"))
    assert [each.label for each in again.classes] == ["a < b & c", "1.5 – 9"]


def test_an_older_desktop_file(tmp_path):
    """Lengths in millimetres, a quoted column, and a class for all other values."""
    path = tmp_path / "old.qml"
    path.write_text(OLD_QML, encoding="utf-8")
    style = LayerStyle.read(path)
    assert (style.column, style.opacity, style.outline_color) == (
        "Name",
        0.5,
        "#9f9f9f",
    )
    assert style.width == pytest.approx(7.559, abs=0.001)
    assert [(c.color, c.value) for c in style.classes] == [
        ("#1b36d4", "Dam"),
        ("#010203", 3),
    ]


class TestAServersFile:
    """An SLD 1.0 file as map servers have them."""

    @pytest.fixture
    def style(self, tmp_path):
        """Return the style read from it."""
        path = tmp_path / "population.sld"
        path.write_text(OLD_SLD, encoding="utf-8")
        return LayerStyle.read(path)

    def test_its_ranges_are_put_in_order(self, style):
        """The rule that outlines every state is not a class."""
        assert (style.name, style.column, style.opacity) == (
            "population",
            "PERSONS",
            0.7,
        )
        assert [(c.color, c.low, c.high) for c in style.classes] == [
            ("#4dff4d", -math.inf, 2e6),
            ("#ff4d4d", 2e6, 4e6),
            ("#4d4dff", 4e6, math.inf),
        ]

    def test_ranges_without_an_end_take_the_datas(self, style):
        """And are left out when the data does not reach them."""
        table = pd.DataFrame({"PERSONS": [5e5, 3e6, 9e6]})
        assert style.options(table)["scheme"] == [5e5, 2e6, 4e6, 9e6]
        few = pd.DataFrame({"PERSONS": [2.5e6, 3e6]})
        options = style.options(few)
        assert (options["scheme"], options["cmap"].colors) == ([2e6, 4e6], ["#ff4d4d"])

    def test_they_need_the_data(self, style):
        """There is nothing to take an end from without it."""
        with pytest.raises(ValueError, match="has no end"):
            style.options()

    def test_they_are_written_without_one(self, style, tmp_path):
        """Infinity is no number to a server."""
        path = style.write(tmp_path / "again.sld")
        assert "inf" not in path.read_text(encoding="utf-8")
        assert _look(LayerStyle.read(path)) == _look(style)


class TestOptions:
    """The keywords a style is drawn with."""

    def test_categories_take_the_colour_of_their_value(self):
        """Whatever the order of the data; a number and its text are one category."""
        style = LayerStyle(
            "polygon",
            (StyleClass("#aa0000", value="2"), StyleClass("#00bb00", value="1")),
            column="code",
        )
        options = style.options(pd.DataFrame({"code": [1, 2, 7]}))
        assert options["scheme"] == "categorical"
        assert options["cmap"].colors == ["#00bb00", "#aa0000", "#cccccc"]

    @pytest.mark.parametrize(
        ("style", "table", "error", "message"),
        [
            (ONE, None, ValueError, "single colour"),
            (CATEGORIES, None, ValueError, "needs the table"),
            (CATEGORIES, pd.DataFrame({"a": [1]}), KeyError, "no column 'use'"),
            (
                LayerStyle(
                    "line",
                    (
                        StyleClass("#111111", low=0, high=1),
                        StyleClass("#222222", low=2, high=3),
                    ),
                    column="n",
                ),
                None,
                ValueError,
                "do not follow",
            ),
        ],
        ids=["one colour", "no table", "no column", "a gap"],
    )
    def test_what_cannot_be_drawn_is_refused(self, style, table, error, message):
        """The message says what is missing."""
        with pytest.raises(error, match=message):
            style.options(table)


FILTER = (
    "<Filter><{0}><PropertyName>a</PropertyName><Literal>1</Literal></{0}></Filter>"
)
SYMBOL = "<PolygonSymbolizer><Fill/></PolygonSymbolizer>"


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("a.txt", "", "ends in .sld or .qml"),
        ("a.sld", "<RasterSymbolizer/>", "no style for points"),
        (
            "a.sld",
            f"<Rule>{FILTER.format('PropertyIsLike')}{SYMBOL}</Rule>",
            "not one value",
        ),
        (
            "a.sld",
            f"<Rule>{FILTER.format('PropertyIsEqualTo')}{SYMBOL}</Rule>"
            f"<Rule>{FILTER.format('PropertyIsLessThan')}{SYMBOL}</Rule>",
            "not all about one column",
        ),
        (
            "a.sld",
            '<Rule><PolygonSymbolizer><Fill><CssParameter name="fill"><Function/></CssParameter></Fill>'
            "</PolygonSymbolizer></Rule>",
            "with a function",
        ),
        ("a.qml", '<qgis><renderer-v2 type="RuleRenderer"/></qgis>', "RuleRenderer"),
        ("a.qml", '<qgis><renderer-v2 type="singleSymbol"/></qgis>', "no symbol"),
        (
            "a.qml",
            '<qgis><renderer-v2 type="categorizedSymbol" attr="a"><categories/>'
            '<symbols><symbol type="fill" name="0"/></symbols></renderer-v2></qgis>',
            "names no class",
        ),
        (
            "a.sld",
            f"<Rule><Filter><PropertyIsEqualTo/></Filter>{SYMBOL}</Rule>",
            "not one value",
        ),
        (
            "a.sld",
            f"<Rule>{FILTER.format('PropertyIsLessThan').replace('>1<', '>inf<')}{SYMBOL}</Rule>",
            "not a finite number",
        ),
    ],
)
def test_a_file_that_says_something_else_is_refused(tmp_path, name, text, message):
    """A style read wrongly is worse than none."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        LayerStyle.read(path)


def test_a_file_cannot_make_the_reader_expand_anything(tmp_path):
    """An entity a file declares stays the text it is."""
    path = tmp_path / "bomb.sld"
    text = ONE.write(tmp_path / "one.sld").read_text(encoding="utf-8")
    declared = '<!DOCTYPE a [<!ENTITY x "ha"><!ENTITY y "&x;&x;&x;">]>'
    path.write_text(
        declared + text.replace("layer</se:Name>", "&y;</se:Name>"), encoding="utf-8"
    )
    assert "haha" not in LayerStyle.read(path).name


@pytest.mark.parametrize(
    ("shape", "classes", "message"),
    [("raster", (StyleClass("#000000"),), "raster"), ("line", (), "one or more")],
)
def test_a_style_that_says_nothing_is_refused(shape, classes, message):
    """Neither format has a place for it."""
    with pytest.raises(ValueError, match=message):
        LayerStyle(shape, classes)


@pytest.mark.parametrize("ending", ["sld", "qml"])
def test_a_code_is_written_as_the_text_it_is(tmp_path, ending):
    """A municipality `0363` is not the number 363, and another program looks for the text."""
    classes = (StyleClass("#aa0000", value="0363"), StyleClass("#00bb00", value="1E5"))
    path = LayerStyle("polygon", classes, column="code").write(tmp_path / f"a.{ending}")
    text = path.read_text(encoding="utf-8")
    assert "0363" in text
    assert "1E5" in text
    assert [each.value for each in LayerStyle.read(path).classes] == ["0363", "1E5"]


def test_a_code_is_told_from_the_number_it_looks_like():
    """The very text comes first, and the same number only after it."""
    classes = (StyleClass("#aa0000", value="363"), StyleClass("#00bb00", value="0363"))
    style = LayerStyle("polygon", classes, column="code")
    options = style.options(pd.DataFrame({"code": ["0363", "363"]}))
    assert options["cmap"].colors == ["#00bb00", "#aa0000"]


def test_a_true_or_false_column_comes_back(tmp_path):
    """QML says what kind of value a category is, and SLD does not."""
    classes = (
        StyleClass("#aa0000", value=np.False_),
        StyleClass("#00bb00", value=True),
    )
    style = LayerStyle("polygon", classes, column="wet")
    qml = LayerStyle.read(style.write(tmp_path / "a.qml"))
    assert [each.value for each in qml.classes] == [False, True]
    sld = LayerStyle.read(style.write(tmp_path / "a.sld"))
    options = sld.options(pd.DataFrame({"wet": [True, False]}))
    assert options["cmap"].colors == ["#aa0000", "#00bb00"]


@pytest.mark.parametrize("ending", ["sld", "qml"])
def test_a_limit_keeps_every_digit(tmp_path, ending):
    """The smallest value of the data is often where the first range starts, and has to be in it."""
    low, high = np.float64(0.20091172890374362), 0.1 + 0.7
    style = LayerStyle("line", (StyleClass("#aa0000", low=low, high=high),), column="n")
    (again,) = LayerStyle.read(style.write(tmp_path / f"a.{ending}")).classes
    assert (again.low, again.high) == (low, high)


@pytest.mark.parametrize(
    ("value", "color"), [(10, "#4d4dff"), (3, "#4dff4d"), (40, "#4d4dff")]
)
def test_data_of_one_value_gets_the_colour_of_its_range(value, color):
    """Also when it lies on the limit between two ranges without an end."""
    classes = (
        StyleClass("#4dff4d", low=-math.inf, high=10),
        StyleClass("#4d4dff", low=10, high=math.inf),
    )
    style = LayerStyle("polygon", classes, column="n")
    options = style.options(pd.DataFrame({"n": [value, value]}))
    edges = options["scheme"]
    assert all(low < high for low, high in zip(edges, edges[1:]))
    held = [low <= value <= high for low, high in zip(edges, edges[1:])]
    assert options["cmap"].colors[held.index(True)] == color


def test_a_file_in_another_encoding(tmp_path):
    """The first line says which, and older servers write Latin-1."""
    text = OLD_SLD.replace("Boundary", "Fronti\u00e8re").replace("&gt; 4M", "\u00eatre")
    path = tmp_path / "a.sld"
    path.write_bytes(text.encode("latin-1"))
    assert LayerStyle.read(path).classes[-1].label == "\u00eatre"


def test_a_file_in_an_encoding_it_does_not_name_is_refused(tmp_path):
    """By name, and not from inside a decoder."""
    path = tmp_path / "a.sld"
    path.write_bytes("<Rule>\u00ea</Rule>".encode("latin-1"))
    with pytest.raises(ValueError, match="a.sld cannot be read as utf-8"):
        LayerStyle.read(path)


def test_a_colour_nobody_can_write_is_named():
    """A browser reads `hsl()`, and a style file does not."""
    with pytest.raises(ValueError, match=r"'hsl\(0, 100%, 50%\)' is not a colour"):
        hex_color("hsl(0, 100%, 50%)")


def test_classes_without_a_colour_are_refused():
    """A class must not go missing because a colour did."""
    scale = Scale(0.0, 9.0, breaks=(0.0, 4.0, 9.0))
    with pytest.raises(ValueError, match="2 classes and 1 colours"):
        LayerStyle.from_scale("line", "depth", scale, ["#ffffff"])


def test_empty_text_is_not_all_other_values(tmp_path):
    """QGIS reads a category without a value as the one for the rest, so it is left out there. SLD can say it."""
    classes = (StyleClass("#aa0000", value=""), StyleClass("#00bb00", value="x"))
    style = LayerStyle("polygon", classes, column="use")
    qml = LayerStyle.read(style.write(tmp_path / "a.qml"))
    sld = LayerStyle.read(style.write(tmp_path / "a.sld"))
    assert [each.value for each in qml.classes] == ["x"]
    assert [each.value for each in sld.classes] == ["", "x"]


def test_a_number_a_file_holds_as_text_is_still_that_number():
    """SLD does not say what kind a value is, and another program may write 1 as `1.0`."""
    classes = (StyleClass("#aa0000", value="town"), StyleClass("#00bb00", value="1.0"))
    style = LayerStyle("polygon", classes, column="code")
    options = style.options(pd.DataFrame({"code": [1, 2]}))
    assert options["cmap"].colors == ["#00bb00", "#cccccc"]


def test_a_tag_that_ends_nothing_is_passed_over(tmp_path):
    """Files are written by hand too."""
    path = tmp_path / "a.sld"
    path.write_text(
        OLD_SLD.replace("<UserStyle>", "</Nothing><UserStyle>"), encoding="utf-8"
    )
    assert len(LayerStyle.read(path).classes) == 3
