"""Keeps a run alive after vehicles have left the picture.

``deep_sort/tracker.py`` line 149 reads ``t.track_id`` from the keys of ``metric4deltrack.samples``, which are strings.
The first frame that deletes a track fills that dictionary, the second one raises AttributeError; the worker then
replays the same frames from its checkpoint and stops at the same place. Emptying the dictionary before each update
leaves nothing to misread. It only archives deleted tracks and nothing in the application reads it. Class level, so
trackers restored from a checkpoint are covered too. Harmless once the original line is corrected."""

from __future__ import annotations

import functools

from trafficlens.ai.deep_sort.tracker import Tracker


def install() -> None:
    original = Tracker.update
    if getattr(original, "_nlsearch", False):
        return

    @functools.wraps(original)
    def update(self, *args, **kwargs):
        self.metric4deltrack.samples = {}
        return original(self, *args, **kwargs)

    update._nlsearch = True
    Tracker.update = update
