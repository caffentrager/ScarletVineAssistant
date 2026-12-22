"""Local SQLite logger for play predictions, observed score errors, and input probes."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parents[3] / "scarlet_vine.db"


@dataclass(frozen=True)
class PredictionRecord:
    id: int
    created_at: str
    turn_current: int | None
    turn_total: int | None
    hand_name: str
    played_cards: tuple[str, ...]
    predicted_score: int
    observed_score_before: int | None
    observed_score_after: int | None
    observed_delta: int | None
    prediction_error: int | None
    notes: str


@dataclass(frozen=True)
class InputProbeRecord:
    id: int
    created_at: str
    action: str
    accepted: bool
    state_before: str
    state_after: str
    detail: str


class MatchLogger:
    """Persists prediction accuracy and input verification events in a local SQLite database."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS play_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    turn_current INTEGER,
                    turn_total INTEGER,
                    hand_name TEXT NOT NULL,
                    played_cards_json TEXT NOT NULL,
                    predicted_score INTEGER NOT NULL,
                    observed_score_before INTEGER,
                    observed_score_after INTEGER,
                    observed_delta INTEGER,
                    prediction_error INTEGER,
                    notes TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS input_probes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    action TEXT NOT NULL,
                    accepted INTEGER NOT NULL,
                    state_before TEXT NOT NULL,
                    state_after TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT ''
                )
                """
            )

    def log_prediction(
        self,
        *,
        hand_name: str,
        played_cards: Sequence[str],
        predicted_score: int,
        observed_score_before: int | None = None,
        observed_score_after: int | None = None,
        turn_current: int | None = None,
        turn_total: int | None = None,
        notes: str = "",
    ) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        observed_delta: int | None = None
        prediction_error: int | None = None
        if observed_score_before is not None and observed_score_after is not None:
            observed_delta = observed_score_after - observed_score_before
            prediction_error = observed_delta - predicted_score

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO play_predictions (
                    created_at, turn_current, turn_total, hand_name, played_cards_json,
                    predicted_score, observed_score_before, observed_score_after,
                    observed_delta, prediction_error, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    turn_current,
                    turn_total,
                    hand_name,
                    json.dumps(list(played_cards)),
                    int(predicted_score),
                    observed_score_before,
                    observed_score_after,
                    observed_delta,
                    prediction_error,
                    notes,
                ),
            )
            return int(cur.lastrowid)

    def log_input_probe(
        self,
        *,
        action: str,
        accepted: bool,
        state_before: str,
        state_after: str,
        detail: str = "",
    ) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO input_probes (
                    created_at, action, accepted, state_before, state_after, detail
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, action, 1 if accepted else 0, state_before, state_after, detail),
            )
            return int(cur.lastrowid)

    def recent_predictions(self, limit: int = 20) -> list[PredictionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, turn_current, turn_total, hand_name, played_cards_json,
                       predicted_score, observed_score_before, observed_score_after,
                       observed_delta, prediction_error, notes
                FROM play_predictions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            PredictionRecord(
                id=row[0],
                created_at=row[1],
                turn_current=row[2],
                turn_total=row[3],
                hand_name=row[4],
                played_cards=tuple(json.loads(row[5])),
                predicted_score=row[6],
                observed_score_before=row[7],
                observed_score_after=row[8],
                observed_delta=row[9],
                prediction_error=row[10],
                notes=row[11],
            )
            for row in rows
        ]

    def recent_probes(self, limit: int = 20) -> list[InputProbeRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, action, accepted, state_before, state_after, detail
                FROM input_probes
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            InputProbeRecord(
                id=row[0],
                created_at=row[1],
                action=row[2],
                accepted=bool(row[3]),
                state_before=row[4],
                state_after=row[5],
                detail=row[6],
            )
            for row in rows
        ]
