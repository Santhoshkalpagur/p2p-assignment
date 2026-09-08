"""
events.py - Event management & logging layer.

Responsible for:
- Creating timestamped behaviour events (Look-Away Start, Look-Away End, Alert Triggered, Target Changed)
- Storing and filtering event history
- Generating session statistics and attention score metrics
- Operating independently of UI presentation
"""

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional


class EventType:
    LOOK_AWAY_START = "LOOK_AWAY_START"
    LOOK_AWAY_END = "LOOK_AWAY_END"
    ATTENTION_ALERT = "ATTENTION_ALERT"
    TARGET_CHANGED = "TARGET_CHANGED"
    SESSION_START = "SESSION_START"
    SESSION_STOP = "SESSION_STOP"


@dataclass
class BehaviourEvent:
    """Represents a single timestamped behaviour event."""
    timestamp: str                  # ISO / formatted string e.g. "17:34:02"
    epoch_time: float               # Unix timestamp
    person_id: str                  # e.g. "Person-1"
    event_type: str                 # EventType constant
    duration: float = 0.0           # Duration in seconds if applicable
    details: str = ""               # Contextual explanation (e.g. "Head turned right 35°")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EventManager:
    """Maintains event history and provides analytics."""

    def __init__(self, max_events: int = 200):
        self.max_events = max_events
        self._events: List[BehaviourEvent] = []

    def clear(self):
        """Clear all event history."""
        self._events.clear()

    def create_event(
        self,
        person_id: str,
        event_type: str,
        duration: float = 0.0,
        details: str = "",
    ) -> BehaviourEvent:
        """Create and record a new timestamped event."""
        now = datetime.now()
        event = BehaviourEvent(
            timestamp=now.strftime("%H:%M:%S"),
            epoch_time=now.timestamp(),
            person_id=person_id,
            event_type=event_type,
            duration=round(duration, 2),
            details=details,
        )

        self._events.append(event)
        if len(self._events) > self.max_events:
            self._events.pop(0)

        return event

    @property
    def history(self) -> List[BehaviourEvent]:
        """Return full event history in chronological order."""
        return list(self._events)

    @property
    def recent_events(self) -> List[BehaviourEvent]:
        """Return events in reverse chronological order (newest first)."""
        return list(reversed(self._events))

    def get_summary_stats(self) -> Dict[str, Any]:
        """Calculate session analytics from event history."""
        alert_count = sum(1 for e in self._events if e.event_type == EventType.ATTENTION_ALERT)
        look_away_events = [e for e in self._events if e.event_type == EventType.LOOK_AWAY_END]
        
        total_look_away_time = sum(e.duration for e in look_away_events)
        max_look_away_time = max((e.duration for e in look_away_events), default=0.0)
        avg_look_away_time = (
            total_look_away_time / len(look_away_events) if look_away_events else 0.0
        )

        return {
            "total_alerts": alert_count,
            "total_distractions": len(look_away_events),
            "total_distraction_time_sec": round(total_look_away_time, 1),
            "max_distraction_sec": round(max_look_away_time, 1),
            "avg_distraction_sec": round(avg_look_away_time, 1),
        }
