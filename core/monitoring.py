"""
monitoring.py - State management & Look-Away Timer Engine.

Responsible for:
- Tracking selected monitoring target person
- Managing look-away timer & alert triggers
- Managing state transitions between Looking Toward & Looking Away
- Calculating session-level Attention Score (% attentive time)
- Maintaining clean, UI-independent MonitoringState representation
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .behaviour import BehaviourState, PersonBehaviourInfo
from .events import BehaviourEvent, EventManager, EventType


@dataclass
class MonitoringState:
    """Represents the complete snapshot of monitoring engine state."""
    monitored_person_id: Optional[str] = None
    detected_people: List[str] = field(default_factory=list)
    current_behaviour: str = BehaviourState.LOOKING_TOWARD
    behaviour_reason: str = "Ready"
    look_away_duration: float = 0.0
    alert_active: bool = False
    alert_threshold: float = 5.0
    total_session_seconds: float = 0.0
    total_toward_seconds: float = 0.0
    total_away_seconds: float = 0.0
    attention_percentage: float = 100.0
    timestamp: float = field(default_factory=time.time)
    event_history: List[BehaviourEvent] = field(default_factory=list)


class MonitoringEngine:
    """Encapsulates business logic for attention monitoring, timers, and alerts."""

    def __init__(
        self,
        alert_threshold: float = 5.0,     # Seconds looking away before triggering alert
        event_manager: Optional[EventManager] = None,
    ):
        self.alert_threshold = alert_threshold
        self.event_manager = event_manager or EventManager()

        self._selected_target_id: Optional[str] = None
        self._look_away_start_time: Optional[float] = None
        self._current_look_away_duration: float = 0.0
        self._alert_fired_for_current_episode: bool = False
        self._last_state: str = BehaviourState.LOOKING_TOWARD

        # Session metrics
        self._session_start_time: float = time.time()
        self._last_update_time: float = time.time()
        self._total_toward_time: float = 0.0
        self._total_away_time: float = 0.0

    def reset(self):
        """Reset monitoring timers and session stats."""
        self._session_start_time = time.time()
        self._last_update_time = time.time()
        self._look_away_start_time = None
        self._current_look_away_duration = 0.0
        self._alert_fired_for_current_episode = False
        self._last_state = BehaviourState.LOOKING_TOWARD
        self._total_toward_time = 0.0
        self._total_away_time = 0.0
        self.event_manager.clear()

    def set_target(self, person_id: Optional[str]):
        """Explicitly select a person ID to monitor."""
        if person_id != self._selected_target_id:
            old_id = self._selected_target_id
            self._selected_target_id = person_id
            if old_id is not None and person_id is not None:
                self.event_manager.create_event(
                    person_id=person_id,
                    event_type=EventType.TARGET_CHANGED,
                    details=f"Target switched from {old_id} to {person_id}",
                )
            # Reset look-away episode when target switches
            self._look_away_start_time = None
            self._current_look_away_duration = 0.0
            self._alert_fired_for_current_episode = False

    def update(
        self,
        active_person_ids: List[str],
        behaviour_map: Dict[str, PersonBehaviourInfo],
    ) -> MonitoringState:
        """
        Process the latest frame's tracking and behaviour data.

        Args:
            active_person_ids: List of currently tracked person IDs.
            behaviour_map: Map of person_id -> PersonBehaviourInfo.

        Returns:
            MonitoringState: Current snapshot of monitoring status.
        """
        now = time.time()
        dt = max(0.0, now - self._last_update_time)
        self._last_update_time = now

        # 1. Resolve monitored target (use selected ID or fallback to primary detected)
        target_id = self._selected_target_id
        if target_id is None or target_id not in active_person_ids:
            target_id = active_person_ids[0] if active_person_ids else None
            self._selected_target_id = target_id

        # 2. Get target's current behaviour
        if target_id and target_id in behaviour_map:
            beh_info = behaviour_map[target_id]
            current_beh = beh_info.state
            reason = beh_info.reason
        else:
            current_beh = BehaviourState.LOOKING_AWAY if active_person_ids else BehaviourState.UNKNOWN
            reason = "No target in frame" if not target_id else "Target undetected"

        # 3. Update session time accumulations
        if current_beh == BehaviourState.LOOKING_TOWARD:
            self._total_toward_time += dt
        elif current_beh == BehaviourState.LOOKING_AWAY:
            self._total_away_time += dt

        total_active_time = self._total_toward_time + self._total_away_time
        attention_score = (
            (self._total_toward_time / total_active_time * 100.0)
            if total_active_time > 0
            else 100.0
        )

        # 4. Look-Away Timer & Alert Transitions
        alert_active = False

        if current_beh == BehaviourState.LOOKING_AWAY:
            if self._look_away_start_time is None:
                self._look_away_start_time = now
                if target_id:
                    self.event_manager.create_event(
                        person_id=target_id,
                        event_type=EventType.LOOK_AWAY_START,
                        details=reason,
                    )

            self._current_look_away_duration = now - self._look_away_start_time

            # Check if alert threshold reached
            if self._current_look_away_duration >= self.alert_threshold:
                alert_active = True
                if not self._alert_fired_for_current_episode and target_id:
                    self.event_manager.create_event(
                        person_id=target_id,
                        event_type=EventType.ATTENTION_ALERT,
                        duration=self._current_look_away_duration,
                        details=f"Distracted for {self._current_look_away_duration:.1f}s ({reason})",
                    )
                    self._alert_fired_for_current_episode = True

        elif current_beh == BehaviourState.LOOKING_TOWARD:
            # Transitioned back from Looking Away -> Toward
            if self._look_away_start_time is not None:
                duration = now - self._look_away_start_time
                if target_id and duration > 0.5:
                    self.event_manager.create_event(
                        person_id=target_id,
                        event_type=EventType.LOOK_AWAY_END,
                        duration=duration,
                        details=f"Returned attention after {duration:.1f}s",
                    )
            # Reset timer
            self._look_away_start_time = None
            self._current_look_away_duration = 0.0
            self._alert_fired_for_current_episode = False

        self._last_state = current_beh

        # 5. Return immutable/clean state snapshot
        return MonitoringState(
            monitored_person_id=target_id,
            detected_people=list(active_person_ids),
            current_behaviour=current_beh,
            behaviour_reason=reason,
            look_away_duration=round(self._current_look_away_duration, 1),
            alert_active=alert_active,
            alert_threshold=self.alert_threshold,
            total_session_seconds=round(total_active_time, 1),
            total_toward_seconds=round(self._total_toward_time, 1),
            total_away_seconds=round(self._total_away_time, 1),
            attention_percentage=round(attention_score, 1),
            timestamp=now,
            event_history=self.event_manager.recent_events,
        )
