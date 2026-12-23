"""AnnotationMixin — notes a viewer writes on the map, kept in a file, with undo and redo."""

from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.annotations import (
    AnnotationHistory,
    AnnotationStore,
    GeoJSONStore,
    Note,
)
from digitalearth.interactive.core.base import _require_holoviz

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


class AnnotationMixin(_MixinBase):
    """Notes on a map.

    A capability mixin of :class:`~digitalearth.interactive.map.InteractiveMap`: it is only ever composed into that
    map class, never instantiated or subclassed on its own.
    """

    #: What `notes` built, read back through the property below.
    _notes_panel: Any = None

    def notes(self, store: Any = None, *, name: str = "notes") -> Self:
        """Let viewers put notes on the map, change them, and take changes back.

        A click with the drawing tool adds a note, dragging moves it and backspace removes it. :attr:`notes_panel`
        holds a table to write the texts in, and buttons for undo and redo. It needs a live kernel or a served app.

        Args:
            store: Where the notes are kept: the path of a GeoJSON file, or an object with `load()` and `save()`
                (:class:`~digitalearth.base.annotations.AnnotationStore`). Every change is written at once, and the
                notes in it are shown to begin with. `None` keeps them only while the map lives.
            name: The layer's name.

        Returns:
            The same map instance, so builder calls chain.

        Note:
            All viewers of one served map share its notes, and a file written from two maps keeps the last change.

        Examples:
            - Notes that are there again tomorrow:
                ```python
                >>> import panel as pn                                        # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).notes("notes.geojson")    # doctest: +SKIP
                >>> pn.Row(m.render(), m.notes_panel).servable()              # doctest: +SKIP

                ```

        See Also:
            draw: a shape for the program to read back, not for people.
        """
        from pathlib import Path

        import pandas as pd
        from holoviews.streams import Pipe, PointDraw
        from pyramids.base.crs import reproject_coordinates

        from digitalearth.interactive.app.dashboard import _require_panel

        pn = _require_panel()
        gv, hv = _require_holoviz()
        kept: AnnotationStore | None = (
            GeoJSONStore(store) if isinstance(store, (str, Path)) else store
        )
        history = AnnotationHistory([kept.load() if kept is not None else ()])
        projection = gv.util.process_crs(self.crs)

        def moved(
            first: list, second: list, source: Any, target: Any
        ) -> tuple[list, list]:
            """Move coordinates between the map's CRS and longitude and latitude."""
            return reproject_coordinates(  # type: ignore[no-any-return]
                first, second, from_crs=source, to_crs=target, precision=None
            )

        def points(data: Any) -> Any:
            """Draw the notes."""
            x, y = moved(
                [note.lon for note in data], [note.lat for note in data], 4326, self.crs
            )
            texts = [note.text for note in data]
            return gv.Points(
                (x, y, texts),
                kdims=["Longitude", "Latitude"],
                vdims=["note"],
                crs=projection,
            ).opts(size=11, color="#d62728", line_color="white", tools=["hover"])

        shown = Pipe(data=history.notes)
        layer = hv.DynamicMap(points, streams=[shown])
        drawn = PointDraw(source=layer, empty_value="")
        self.add_layer(layer, name=name, kind="custom:holoviews")
        table = pn.widgets.Tabulator(
            _as_table(pd, history.notes),
            editors={"lon": None, "lat": None},
            show_index=False,
            width=320,
        )
        state = {"busy": False}

        def show(notes: tuple[Note, ...], *, redraw: bool) -> None:
            """Bring the table, the file and, when they came from elsewhere, the points up to date."""
            state["busy"] = True
            try:
                table.value = _as_table(pd, notes)
                if redraw:
                    shown.send(notes)
                if kept is not None:
                    kept.save(notes)
            finally:
                state["busy"] = False

        def on_draw(data: Any) -> None:
            """Take over what the drawing tool made."""
            if state["busy"] or not data:
                return
            xs, ys = list(data["Longitude"]), list(data["Latitude"])
            texts = [str(text or "") for text in data.get("note", [""] * len(xs))]
            lon, lat = moved(xs, ys, self.crs, 4326)
            notes = tuple(
                Note(round(one, 7), round(two, 7), text)
                for one, two, text in zip(lon, lat, texts, strict=True)
            )
            if notes != history.notes:
                history.push(notes)
                show(notes, redraw=False)

        def on_edit(_event: Any) -> None:
            """Take over a text written in the table."""
            rows = table.value.itertuples(index=False)
            history.push(tuple(Note(row.lon, row.lat, str(row.note)) for row in rows))
            show(history.notes, redraw=True)

        drawn.param.watch(lambda event: on_draw(event.new), "data")
        table.on_edit(on_edit)
        undo = pn.widgets.Button(name="Undo", width=90)
        redo = pn.widgets.Button(name="Redo", width=90)
        undo.on_click(lambda _event: show(history.undo(), redraw=True))
        redo.on_click(lambda _event: show(history.redo(), redraw=True))
        self._note_stream = drawn
        self._notes_panel = pn.Column(pn.Row(undo, redo), table)
        return self

    @property
    def notes_panel(self) -> Any:
        """The table and the buttons :meth:`notes` built, or `None` before it is called."""
        return self._notes_panel


def _as_table(pd: Any, notes: tuple[Note, ...]) -> Any:
    """Return the notes as the table shows them."""
    return pd.DataFrame(
        {
            "note": [note.text for note in notes],
            "lon": [note.lon for note in notes],
            "lat": [note.lat for note in notes],
        }
    )
