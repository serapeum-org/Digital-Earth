"""What a popup or tooltip shows for one feature, as a value.

A popup used to be a list of column names. :class:`DetailField` says how one column reads — its label, its number
format, whether it is a link or an image — and :class:`FeatureDetails` is the ordered set of them with an optional
title. Both are plain values, so they are written into the layer's description. (A figure drawn
again from its description serves the text; binding a popup is a call on the map, as it always was.)

**Two halves, one template.** :meth:`FeatureDetails.template` writes the mustache template both engines fill in:
MapLibre for a style layer and deck.gl for a GPU layer. Mustache inserts a value and escapes it, and can do nothing else
with it, so a formatted number has to be in the data already. :meth:`FeatureDetails.shown_values` works those out here
and the drawers serve them beside the feature's own attributes.
"""

import html
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from digitalearth.base.spec import LayerSpec
from digitalearth.base.symbology import is_null

__all__ = [
    "DETAIL_KINDS",
    "DetailField",
    "FeatureDetails",
    "recorded_details",
    "with_shown_values",
]

#: How a value may be read: as it is, as a formatted number or date, as a picture, or as a link.
DETAIL_KINDS: tuple[str, ...] = ("text", "number", "date", "image", "link")

#: The start of every property name the tier adds to a feature for its popup. The colon keeps it apart from a column a
#: caller could name, and holds no dot, which mustache would read as a path.
SHOWN_PREFIX = "de:"

#: A column name a template can hold as it is. In mustache a dot is a path, a brace ends the tag, and a name starting
#: with one of its marks — `{{#name}}` opens a section — is a command. A name in spaces is trimmed, and then not found.
_TEMPLATE_NAME = re.compile(r"[^\s.{}#^/>&=!]([^.{}]*[^\s.{}])?")

#: The only addresses a link or an image may open. A `javascript:` address in the data would run as script.
_SAFE_SCHEMES = frozenset({"http", "https"})


@dataclass(frozen=True)
class DetailField:
    """One line of a popup or tooltip: which column it shows, and how it reads.

    Attributes:
        name: The attribute column.
        label: The heading beside the value; `None` uses the column's name.
        kind: One of :data:`DETAIL_KINDS`. `"image"` shows the picture at the column's address, and `"link"` a
            link to it whose text is the label.
        digits: Decimal places, for `kind="number"`. `None` keeps the value's own.
        prefix: Text before the value, such as a currency sign.
        suffix: Text after the value, such as a unit.

    Raises:
        ValueError: for a name that is not a non-empty string, a `kind` that is not one of the five, or a `digits`
            that is negative or given to something other than a number.

    Examples:
        - A number with its unit:
            ```python
            >>> from digitalearth.web import DetailField
            >>> area = DetailField("area", label="Area", kind="number", digits=1, suffix=" km²")
            >>> area.shown(1234.56)
            '1,234.6 km²'

            ```
        - A missing value shows nothing, not a bare unit:
            ```python
            >>> from digitalearth.web import DetailField
            >>> DetailField("area", kind="number", suffix=" km²").shown(None)
            ''

            ```
    """

    name: str
    label: str | None = None
    kind: str = "text"
    digits: int | None = None
    prefix: str = ""
    suffix: str = ""

    def __post_init__(self) -> None:
        """Refuse a field no popup could show.

        Raises:
            ValueError: as described on the class.
        """
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(
                f"DetailField name must be a column name; got {self.name!r}"
            )
        if self.kind not in DETAIL_KINDS:
            raise ValueError(
                f"DetailField kind must be one of {list(DETAIL_KINDS)}; got {self.kind!r}"
            )
        if self.digits is not None and (self.kind != "number" or self.digits < 0):
            raise ValueError(
                f"DetailField digits= is the number of decimal places of a kind='number' field; got "
                f"digits={self.digits!r} with kind={self.kind!r}"
            )

    @property
    def heading(self) -> str:
        """The label shown beside the value.

        Returns:
            `label`, or the column's name when none was given.
        """
        return self.name if self.label is None else self.label

    @property
    def is_plain(self) -> bool:
        """Whether the column can be shown as it is, with nothing worked out for it.

        Returns:
            `False` when the value is formatted, checked or given a prefix, and for a name a template cannot hold.
        """
        return (
            self.kind == "text"
            and not self.prefix
            and not self.suffix
            and _TEMPLATE_NAME.fullmatch(self.name) is not None
        )

    def shown(self, value: Any) -> str:
        """Return the text this field shows for one value.

        Args:
            value: The attribute's value.

        Returns:
            The text, not yet escaped; empty for a missing value, and for a link or image whose address is not
            `http` or `https`. A value that is not the number or date the field expects, such as `"n/a"`, is shown
            as it is.
        """
        if is_null(value):
            return ""
        if self.kind in {"image", "link"}:
            address = str(value).strip()
            try:
                return address if urlsplit(address).scheme in _SAFE_SCHEMES else ""
            except ValueError:  # not an address at all, such as "http://[x"
                return ""
        write = {"number": self._number, "date": self._date}.get(self.kind, str)
        try:
            text = write(value)
        except (TypeError, ValueError):
            return str(value)
        return f"{self.prefix}{text}{self.suffix}" if text else ""

    def _number(self, value: Any) -> str:
        """Write a number with thousands separators and this field's decimal places.

        Args:
            value: Anything `float` reads.

        Returns:
            The number, or an empty string when it is not finite.
        """
        number = float(value)
        if not math.isfinite(number):
            return ""
        if self.digits is not None:
            return f"{number:,.{self.digits}f}"
        return f"{int(number):,}" if number.is_integer() else f"{number:,}"

    @staticmethod
    def _date(value: Any) -> str:
        """Write a date, with its time only when it has one.

        Args:
            value: A date, a timestamp, or text pandas reads as one.

        Returns:
            `2026-01-31`, or `2026-01-31 14:30` when the time is not midnight; empty for text that says there is no
            date, such as `""`.
        """
        import pandas as pd

        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            return ""
        midnight = stamp == stamp.normalize()
        return str(stamp.strftime("%Y-%m-%d" if midnight else "%Y-%m-%d %H:%M"))

    def markup(self, tag: str) -> str:
        """Return the template for this field's value.

        Args:
            tag: The mustache name that holds the value.

        Returns:
            The value's tag, wrapped in an element for an image or a link. The wrapper is written only when there is
            a value, so a missing address leaves no broken picture.
        """
        value = f"{{{{ {tag} }}}}"
        if self.kind == "image":
            element = f'<img src="{value}" alt="{html.escape(self.heading)}" style="max-width:220px">'
        elif self.kind == "link":
            element = (
                f'<a href="{value}" target="_blank" rel="noopener noreferrer">'
                f"{html.escape(self.heading)}</a>"
            )
        else:
            return value
        return f"{{{{#{tag}}}}}{element}{{{{/{tag}}}}}"


@dataclass(frozen=True)
class FeatureDetails:
    """Everything one popup or tooltip shows, in order.

    Attributes:
        fields: The lines, at least one.
        title: The column whose value heads the box, or `None` for no heading.

    Raises:
        ValueError: when there is nothing to show.

    Examples:
        - Column names and described fields mix freely:
            ```python
            >>> from digitalearth.web import DetailField, FeatureDetails
            >>> details = FeatureDetails.of(["name", DetailField("pop", kind="number")], title="name")
            >>> [field.name for field in details.fields]
            ['name', 'pop']

            ```
        - It survives being written down:
            ```python
            >>> from digitalearth.web import FeatureDetails
            >>> details = FeatureDetails.of("name")
            >>> FeatureDetails.from_dict(details.to_dict()) == details
            True

            ```
    """

    fields: tuple[DetailField, ...]
    title: str | None = None

    def __post_init__(self) -> None:
        """Store the fields as a tuple and refuse an empty box.

        Raises:
            ValueError: as described on the class.
        """
        object.__setattr__(self, "fields", tuple(self.fields))
        if not self.fields:
            raise ValueError("FeatureDetails needs at least one field to show")

    @classmethod
    def of(
        cls,
        fields: "str | DetailField | Iterable[str | DetailField]",
        *,
        title: str | None = None,
    ) -> "FeatureDetails":
        """Build the details from what a caller wrote.

        Args:
            fields: One field or several, each a column name or a :class:`DetailField`.
            title: The column that heads the box.

        Returns:
            The details.

        Raises:
            ValueError: when `fields` is empty.
        """
        listed: Iterable[str | DetailField] = (
            [fields] if isinstance(fields, (str, DetailField)) else fields
        )
        return cls(
            tuple(
                item if isinstance(item, DetailField) else DetailField(str(item))
                for item in listed
            ),
            title,
        )

    @property
    def names(self) -> tuple[str, ...]:
        """The columns read, title included, each once.

        Returns:
            The column names in the order they are shown.
        """
        titled = () if self.title is None else (self.title,)
        return tuple(dict.fromkeys((*titled, *(field.name for field in self.fields))))

    def _tags(self, slot: str) -> dict[DetailField, str]:
        """Return the property that holds each field's text.

        Args:
            slot: Which binding this is — `"click"` or `"hover"`. One column may be shown two ways on one layer.

        Returns:
            The field's own column when it is plain, and a property of ours otherwise.
        """
        lines = self.fields
        if self.title is not None:
            lines = (*lines, DetailField(self.title))
        return {
            field: field.name if field.is_plain else f"{SHOWN_PREFIX}{slot}:{index}"
            for index, field in enumerate(lines)
        }

    def template(self, slot: str, *, prefix: str = "") -> str:
        """Write the mustache template that shows these details.

        Args:
            slot: `"click"` or `"hover"`, as :meth:`shown_values` was given it.
            prefix: Where the attributes sit in what the engine passes: empty for MapLibre, `"properties."` for a
                deck.gl row.

        Returns:
            The template. A single plain field without a label or title is its bare value; anything else is one
            labelled line per field.
        """
        tags = self._tags(slot)
        first = self.fields[0]
        bare = len(self.fields) == 1 and self.title is None and first.label is None
        if bare:
            return first.markup(prefix + tags[first])
        lines = []
        if self.title is not None:
            heading = DetailField(self.title)
            lines.append(
                f"<strong>{heading.markup(prefix + tags[heading])}</strong><br>"
            )
        for field in self.fields:
            value = field.markup(prefix + tags[field])
            label = f"<b>{html.escape(field.heading)}</b>: "
            # A link already reads as its label, so a heading beside it would say it twice.
            lines.append(f"{'' if field.kind == 'link' else label}{value}<br>")
        return "".join(lines)

    def properties(self, slot: str) -> tuple[str, ...]:
        """The properties the template reads.

        Args:
            slot: `"click"` or `"hover"`.

        Returns:
            Each property's name once: a column, or one of ours that holds a column's formatted text.
        """
        return tuple(dict.fromkeys(self._tags(slot).values()))

    @property
    def is_plain(self) -> bool:
        """Whether every field is shown as it is, so nothing has to be added to the features.

        Returns:
            `False` as soon as one field is formatted.
        """
        return not any(tag.startswith(SHOWN_PREFIX) for tag in self.properties(""))

    def shown_values(
        self, columns: Mapping[str, Sequence[Any]], slot: str
    ) -> dict[str, list[str]]:
        """Work out the text of every field that cannot be shown as it is.

        Args:
            columns: The layer's attributes by column name — a data frame reads as one.
            slot: `"click"` or `"hover"`.

        Returns:
            One list of texts per added property, a text per feature; empty when every field is plain.
        """
        return {
            tag: [field.shown(value) for value in columns[field.name]]
            for field, tag in self._tags(slot).items()
            if not field.is_plain
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the plain-dict form a figure stores.

        Returns:
            `fields`, each with only what differs from the default, and `title` when there is one.
        """
        out: dict[str, Any] = {
            "fields": [
                {
                    key: value
                    for key, value in vars(field).items()
                    if key == "name" or value != getattr(DetailField, key)
                }
                for field in self.fields
            ]
        }
        if self.title is not None:
            out["title"] = self.title
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureDetails":
        """Rebuild the details from their dict form.

        Args:
            data: A mapping as produced by :meth:`to_dict`.

        Returns:
            The details, validated as the constructor validates them.
        """
        return cls(
            tuple(DetailField(**dict(field)) for field in data["fields"]),
            data.get("title"),
        )


def recorded_details(layer: LayerSpec) -> dict[str, FeatureDetails]:
    """Return the details a layer's description holds, by the event that shows them.

    Args:
        layer: The layer's description.

    Returns:
        `{"click": ..., "hover": ...}` with whichever were recorded; empty for most layers.
    """
    held = layer.symbology.props.get("details") or {}
    return {slot: FeatureDetails.from_dict(details) for slot, details in held.items()}


def with_shown_values(frame: Any, layer: LayerSpec) -> Any:
    """Return a layer's features with the formatted text its popup or tooltip reads.

    Args:
        frame: The features about to be served.
        layer: The layer's description.

    Returns:
        The frame itself when nothing is formatted, else a copy with one property more per formatted field.
    """
    added: dict[str, list[str]] = {}
    for slot, details in recorded_details(layer).items():
        added.update(details.shown_values(frame, slot))
    return frame.assign(**added) if added else frame
