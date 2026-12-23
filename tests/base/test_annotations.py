"""Notes: a step back and forward, and a file that keeps them."""

import json

import pytest

from digitalearth.base.annotations import AnnotationHistory, GeoJSONStore, Note

HERE, THERE = Note(4.9, 52.4, "here"), Note(5.1, 52.1)


class TestHistory:
    """Undo and redo."""

    def test_changes_are_taken_back_and_put_there_again(self):
        """As far as there are any."""
        history = AnnotationHistory()
        history.push((HERE,))
        history.push((HERE, THERE))
        assert history.undo() == (HERE,)
        assert history.undo() == ()
        assert history.undo() == ()
        assert history.redo() == (HERE,)
        assert history.redo() == (HERE, THERE)
        assert history.redo() == (HERE, THERE)

    def test_a_new_change_forgets_what_was_undone(self):
        """There is one line of history."""
        history = AnnotationHistory()
        history.push((HERE,))
        history.undo()
        history.push((THERE,))
        assert history.redo() == (THERE,)
        assert history.undo() == ()

    def test_the_same_state_is_not_kept_twice(self):
        """One step back is one change."""
        history = AnnotationHistory([(HERE,)])
        history.push((HERE,))
        assert len(history.states) == 1


class TestGeoJSONStore:
    """A file other programs read."""

    def test_notes_come_back(self, tmp_path):
        """None before there is a file, and no half-written file beside it."""
        store = GeoJSONStore(tmp_path / "notes.geojson")
        assert store.load() == ()
        store.save((HERE, THERE))
        assert store.load() == (HERE, THERE)
        assert [file.name for file in tmp_path.iterdir()] == ["notes.geojson"]

    def test_a_file_from_elsewhere_gives_its_points(self, tmp_path):
        """What is no point, or has no text, does no harm."""
        rows = [
            {
                "type": "Feature",
                "properties": None,
                "geometry": {"type": "Point", "coordinates": [1, 2, 3]},
            },
            {"type": "Feature", "properties": {}, "geometry": None},
            {
                "type": "Feature",
                "properties": {},
                "geometry": {"type": "LineString", "coordinates": []},
            },
        ]
        file = tmp_path / "other.geojson"
        file.write_text(json.dumps({"type": "FeatureCollection", "features": rows}))
        assert GeoJSONStore(str(file)).load() == (Note(1.0, 2.0),)

    def test_a_broken_file_is_not_taken_for_an_empty_one(self, tmp_path):
        """The next note would overwrite it."""
        file = tmp_path / "broken.geojson"
        file.write_text("{")
        store = GeoJSONStore(file)
        with pytest.raises(json.JSONDecodeError):
            store.load()
