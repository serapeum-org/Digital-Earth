"""Notes a viewer puts on a map: what they are, how to take a step back, and where they are kept.

No renderer and no widget here, so each part can be used and tested on its own.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

__all__ = ["AnnotationHistory", "AnnotationStore", "GeoJSONStore", "Note"]


@dataclass(frozen=True)
class Note:
    """One note on the map.

    Attributes:
        lon: The longitude of the place.
        lat: Its latitude.
        text: What is written there.
    """

    lon: float
    lat: float
    text: str = ""


@dataclass
class AnnotationHistory:
    """The notes as they are, and as they were before each change.

    Attributes:
        states: Every state, the oldest first. There is always one.
        at: Which of them is shown now.

    Examples:
        - A note added, taken back, and put there again:
            ```python
            >>> from digitalearth.base.annotations import AnnotationHistory, Note
            >>> history = AnnotationHistory()
            >>> history.push((Note(4.9, 52.4, "here"),))
            >>> len(history.undo()), len(history.redo())
            (0, 1)

            ```
    """

    states: list[tuple[Note, ...]] = field(default_factory=lambda: [()])
    at: int = 0

    @property
    def notes(self) -> tuple[Note, ...]:
        """The notes as they are now."""
        return self.states[self.at]

    def push(self, notes: tuple[Note, ...]) -> None:
        """Make this the present state. What had been undone is forgotten; a state like the last is not kept twice.

        Args:
            notes: All the notes.
        """
        if notes != self.notes:
            self.states = [*self.states[: self.at + 1], notes]
            self.at += 1

    def undo(self) -> tuple[Note, ...]:
        """Go one change back, if there is one, and return the notes."""
        self.at = max(self.at - 1, 0)
        return self.notes

    def redo(self) -> tuple[Note, ...]:
        """Go one change forward again, if there is one, and return the notes."""
        self.at = min(self.at + 1, len(self.states) - 1)
        return self.notes


class AnnotationStore(Protocol):
    """Where notes are kept between sessions. Anything with these two methods will do."""

    def load(self) -> tuple[Note, ...]:
        """Return the notes kept, or none when there is nothing yet."""

    def save(self, notes: tuple[Note, ...]) -> None:
        """Keep these notes instead of the ones before."""


@dataclass(frozen=True)
class GeoJSONStore:
    """Notes kept in a GeoJSON file of their own, which any GIS program opens.

    Attributes:
        path: The file. It is made at the first note.
    """

    path: str | Path

    def load(self) -> tuple[Note, ...]:
        """See :meth:`AnnotationStore.load`.

        Raises:
            ValueError: when the file holds anything but notes: another column, a line, an area. It is left as it is.
        """
        import json

        file = Path(self.path)
        if not file.exists():
            return ()
        rows = json.loads(file.read_text(encoding="utf-8"))["features"]
        notes = []
        for row in rows:
            place, held = row.get("geometry") or {}, row.get("properties") or {}
            if place.get("type") != "Point" or set(held) - {"note"}:
                raise ValueError(
                    f"{file} holds more than notes, and writing notes to it would lose the rest; keep the notes in a "
                    "file of their own"
                )
            lon, lat = place["coordinates"][:2]
            notes.append(Note(float(lon), float(lat), str(held.get("note") or "")))
        return tuple(notes)

    def save(self, notes: tuple[Note, ...]) -> None:
        """See :meth:`AnnotationStore.save`. A crash half-way leaves the file as it was."""
        import json

        rows: list[dict[str, Any]] = [
            {
                "type": "Feature",
                "properties": {"note": note.text},
                "geometry": {"type": "Point", "coordinates": [note.lon, note.lat]},
            }
            for note in notes
        ]
        file = Path(self.path)
        written = file.with_name(file.name + ".part")
        collection = {"type": "FeatureCollection", "features": rows}
        written.write_text(json.dumps(collection, indent=1), encoding="utf-8")
        written.replace(file)
