from visionops.analytics.rules import RuleEngine
from visionops.config import CameraConfig, ZoneRule
from visionops.schemas import EventType

from .conftest import make_track

W, H = 1000, 1000
CLASSES = ["person", "vehicle", "bag"]


def run(engine, frames, fps=10.0, t0=1000.0):
    """frames: list of lists of TrackState. Returns all events."""
    out = []
    for i, tracks in enumerate(frames):
        out += engine.process(tracks, t0 + i / fps, W, H)
    return out


def test_intrusion_requires_debounce(camera):
    eng = RuleEngine(camera, CLASSES, min_frames=3)
    # 2 frames inside then out -> no event
    evs = run(eng, [[make_track(1, 800, 500)]] * 2 + [[make_track(1, 200, 500)]])
    assert evs == []
    evs = run(eng, [[make_track(2, 800, 500)]] * 3, t0=2000)
    assert [e.type for e in evs] == [EventType.ZONE_INTRUSION]
    e = evs[0]
    assert e.zone_id == "dock" and e.track_id == 2 and e.class_name == "person"
    assert 0 <= e.bbox[0] <= 1 and e.bbox[3] == 0.5


def test_uses_foot_point_not_centre(camera):
    eng = RuleEngine(camera, CLASSES, min_frames=1)
    # Box straddles x=500 but foot centre is at x=480 (outside)
    assert run(eng, [[make_track(1, 480, 500, w=200)]] * 5) == []


def test_class_filter(camera):
    eng = RuleEngine(camera, CLASSES, min_frames=1)
    assert run(eng, [[make_track(1, 800, 500, cls=1)]] * 5) == []


def test_cooldown_suppresses_repeat_alerts(camera):
    eng = RuleEngine(camera, CLASSES, min_frames=1, exit_grace=0.0)
    inside, outside = [make_track(1, 800, 500)], [make_track(1, 100, 500)]
    evs = run(eng, [inside, outside, outside, inside, outside, outside, inside])
    assert sum(e.type == EventType.ZONE_INTRUSION for e in evs) == 1


def test_loitering_fires_once_after_dwell(camera):
    eng = RuleEngine(camera, CLASSES, min_frames=3)
    evs = run(eng, [[make_track(7, 800, 500)]] * 80)  # 8 s at 10 fps, threshold 5 s
    types = [e.type for e in evs]
    assert types.count(EventType.ZONE_INTRUSION) == 1
    assert types.count(EventType.LOITERING) == 1
    loiter = next(e for e in evs if e.type == EventType.LOITERING)
    assert 5.0 <= loiter.dwell_seconds < 5.2


def test_brief_exit_within_grace_does_not_reset_dwell(camera):
    eng = RuleEngine(camera, CLASSES, min_frames=1, exit_grace=2.0)
    inside, outside = [make_track(1, 800, 500)], [make_track(1, 100, 500)]
    frames = [inside] * 30 + [outside] * 5 + [inside] * 30  # 0.5 s excursion
    evs = run(eng, frames)
    assert [e.type for e in evs].count(EventType.LOITERING) == 1


def test_long_exit_resets_dwell(camera):
    eng = RuleEngine(camera, CLASSES, min_frames=1, exit_grace=1.0)
    inside, outside = [make_track(1, 800, 500)], [make_track(1, 100, 500)]
    frames = [inside] * 40 + [outside] * 30 + [inside] * 40  # 4 s in, 3 s out, 4 s in
    evs = run(eng, frames)
    assert [e.type for e in evs].count(EventType.LOITERING) == 0


def test_loiter_only_zone_emits_no_intrusion():
    zone = ZoneRule(
        id="atm",
        name="ATM",
        polygon=[(0, 0), (1, 0), (1, 1), (0, 1)],
        intrusion=False,
        loiter_seconds=1.0,
    )
    eng = RuleEngine(CameraConfig(id="c", url="x", zones=[zone]), CLASSES, min_frames=1)
    evs = run(eng, [[make_track(1, 500, 500)]] * 20)
    assert [e.type for e in evs] == [EventType.LOITERING]


def test_state_is_garbage_collected(camera):
    eng = RuleEngine(camera, CLASSES, min_frames=1, stale_after=1.0)
    run(eng, [[make_track(1, 800, 500)]] * 3)
    run(eng, [[]] * 30, t0=1001)
    assert eng.zones[0].presence == {}
