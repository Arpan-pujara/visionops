"""Zone-intrusion and loitering rule engine.

Per camera, per (zone, track) we keep a small state machine:

    OUTSIDE --(inside for `min_frames` consecutive frames)--> INSIDE   => zone_intrusion
    INSIDE  --(dwell >= loiter_seconds)----------------------> LOITERING => loitering (once/visit)
    INSIDE  --(outside for > exit_grace seconds)-------------> OUTSIDE

Design choices that matter in production:
  * Uses the box *foot point* (bottom-centre), not the centre: a person standing just outside a
    doorway polygon would otherwise "intrude" because their head overlaps it.
  * ``min_frames`` debounce + ``exit_grace`` hysteresis kill boundary flicker, which is the #1
    source of alert spam.
  * Per-(zone, track) cooldown so one person walking in and out doesn't page someone 10 times.
  * All time comes from frame timestamps, so the engine is deterministic and unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from visionops.analytics.geometry import points_in_polygon
from visionops.config import CameraConfig, ZoneRule
from visionops.schemas import Event, EventType, TrackState


@dataclass(slots=True)
class _Presence:
    entered_at: float | None = None  # confirmed entry time (start of dwell)
    first_inside_at: float | None = None
    consecutive_inside: int = 0
    last_inside_at: float = 0.0
    last_seen_at: float = 0.0
    confirmed: bool = False
    loiter_fired: bool = False


@dataclass
class _ZoneState:
    rule: ZoneRule
    polygon: np.ndarray  # normalised
    presence: dict[int, _Presence] = field(default_factory=dict)
    last_alert: dict[tuple[EventType, int], float] = field(default_factory=dict)


class RuleEngine:
    def __init__(
        self,
        camera: CameraConfig,
        class_names: list[str],
        site_id: str = "default",
        min_frames: int = 3,
        exit_grace: float = 2.0,
        stale_after: float = 10.0,
    ) -> None:
        self.camera_id = camera.id
        self.site_id = site_id
        self.class_names = class_names
        self.min_frames = min_frames
        self.exit_grace = exit_grace
        self.stale_after = stale_after
        self.zones = [_ZoneState(z, np.asarray(z.polygon, dtype=np.float64)) for z in camera.zones]

    def _class_name(self, cid: int) -> str:
        return self.class_names[cid] if 0 <= cid < len(self.class_names) else str(cid)

    def _cooldown_ok(self, zs: _ZoneState, etype: EventType, tid: int, ts: float) -> bool:
        last = zs.last_alert.get((etype, tid))
        if last is not None and ts - last < zs.rule.cooldown_seconds:
            return False
        zs.last_alert[(etype, tid)] = ts
        return True

    def _event(
        self, etype: EventType, zs: _ZoneState, t: TrackState, ts: float, w: int, h: int, **kw
    ) -> Event:
        x1, y1, x2, y2 = (float(v) for v in t.box)
        return Event(
            type=etype,
            camera_id=self.camera_id,
            site_id=self.site_id,
            zone_id=zs.rule.id,
            zone_name=zs.rule.name,
            track_id=t.track_id,
            class_name=self._class_name(t.class_id),
            confidence=round(float(t.score), 4),
            bbox=[round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
            ts=ts,
            **kw,
        )

    def process(self, tracks: list[TrackState], ts: float, width: int, height: int) -> list[Event]:
        events: list[Event] = []
        if not self.zones:
            return events
        feet = (
            np.array([t.foot_point for t in tracks], dtype=np.float64) / [width, height]
            if tracks
            else np.zeros((0, 2))
        )

        for zs in self.zones:
            rule = zs.rule
            eligible = np.array(
                [self._class_name(t.class_id) in rule.classes for t in tracks], bool
            )
            inside = points_in_polygon(feet, zs.polygon) & eligible if tracks else eligible

            for t, is_in in zip(tracks, inside, strict=True):
                p = zs.presence.setdefault(t.track_id, _Presence())
                p.last_seen_at = ts
                if is_in:
                    if p.consecutive_inside == 0 and not p.confirmed:
                        p.first_inside_at = ts
                    p.consecutive_inside += 1
                    p.last_inside_at = ts
                    if not p.confirmed and p.consecutive_inside >= self.min_frames:
                        p.confirmed = True
                        p.entered_at = p.first_inside_at
                        if rule.intrusion and self._cooldown_ok(
                            zs, EventType.ZONE_INTRUSION, t.track_id, ts
                        ):
                            events.append(
                                self._event(EventType.ZONE_INTRUSION, zs, t, ts, width, height)
                            )
                    if (
                        p.confirmed
                        and rule.loiter_seconds is not None
                        and not p.loiter_fired
                        and p.entered_at is not None
                        and ts - p.entered_at >= rule.loiter_seconds
                    ):
                        p.loiter_fired = True
                        if self._cooldown_ok(zs, EventType.LOITERING, t.track_id, ts):
                            events.append(
                                self._event(
                                    EventType.LOITERING,
                                    zs,
                                    t,
                                    ts,
                                    width,
                                    height,
                                    dwell_seconds=round(ts - p.entered_at, 2),
                                )
                            )
                else:
                    if not p.confirmed:
                        p.consecutive_inside = 0
                    elif ts - p.last_inside_at > self.exit_grace:
                        zs.presence[t.track_id] = _Presence(last_seen_at=ts)

            # Garbage-collect tracks the tracker has dropped.
            for tid in [
                k for k, p in zs.presence.items() if ts - p.last_seen_at > self.stale_after
            ]:
                del zs.presence[tid]
            for key in [
                k
                for k, v in zs.last_alert.items()
                if ts - v > max(rule.cooldown_seconds, self.stale_after) * 2
            ]:
                del zs.last_alert[key]
        return events
