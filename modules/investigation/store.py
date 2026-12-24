"""Persistent SQLite storage for daily investigations."""

from contextlib import contextmanager
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator
from uuid import uuid4


class InvestigationStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @contextmanager
    def _connection(self, *, initialize_schema: bool = False) -> Iterator[sqlite3.Connection]:
        if initialize_schema:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                if initialize_schema:
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS investigations (
                            id TEXT PRIMARY KEY,
                            created_at TEXT NOT NULL,
                            target_date TEXT NOT NULL,
                            question TEXT NOT NULL,
                            status TEXT NOT NULL CHECK (
                                status IN ('running', 'completed', 'failed')
                            ),
                            analyst_model TEXT NOT NULL,
                            reviewer_model TEXT NOT NULL,
                            evidence_json TEXT NOT NULL,
                            analyst_json TEXT,
                            reviewer_json TEXT,
                            error TEXT
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS investigation_pipeline (
                            investigation_id TEXT PRIMARY KEY,
                            target_date TEXT NOT NULL,
                            question TEXT NOT NULL,
                            data_status TEXT NOT NULL CHECK (data_status = 'ready'),
                            analysis_status TEXT NOT NULL CHECK (
                                analysis_status IN (
                                    'open', 'waiting_vram', 'running',
                                    'completed', 'failed'
                                )
                            ),
                            review_status TEXT NOT NULL CHECK (
                                review_status IN (
                                    'blocked', 'open', 'waiting_vram', 'running',
                                    'completed', 'failed'
                                )
                            ),
                            error TEXT,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL,
                            UNIQUE(target_date, question),
                            FOREIGN KEY (investigation_id)
                                REFERENCES investigations(id)
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_investigation_pipeline_date
                        ON investigation_pipeline(target_date, created_at)
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS hypotheses (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            investigation_id TEXT NOT NULL,
                            target_date TEXT NOT NULL,
                            hypothesis_index INTEGER NOT NULL,
                            claim TEXT NOT NULL,
                            evidence_refs_json TEXT NOT NULL,
                            alternatives_json TEXT NOT NULL,
                            proposed_test TEXT NOT NULL,
                            investigation_verdict TEXT NOT NULL CHECK (
                                investigation_verdict IN (
                                    'supported', 'partially_supported',
                                    'unsupported', 'insufficient_evidence'
                                )
                            ),
                            created_at TEXT NOT NULL,
                            UNIQUE(investigation_id, hypothesis_index),
                            FOREIGN KEY (investigation_id)
                                REFERENCES investigations(id)
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_hypotheses_date
                        ON hypotheses(target_date, id)
                        """
                    )
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _encode(value: Any) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )

    @staticmethod
    def _decode_record(row: sqlite3.Row, *, include_evidence: bool) -> dict[str, Any]:
        record = {
            "id": row["id"],
            "created_at": row["created_at"],
            "target_date": row["target_date"],
            "question": row["question"],
            "status": row["status"],
            "analyst_model": row["analyst_model"],
            "reviewer_model": row["reviewer_model"],
            "analysis": json.loads(row["analyst_json"]) if row["analyst_json"] else None,
            "review": json.loads(row["reviewer_json"]) if row["reviewer_json"] else None,
            "error": row["error"],
        }
        if include_evidence:
            record["evidence"] = json.loads(row["evidence_json"])
        return record

    def create(
        self,
        target_date: date,
        question: str,
        analyst_model: str,
        reviewer_model: str,
        evidence: dict[str, Any],
    ) -> str:
        investigation_id = uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connection(initialize_schema=True) as connection:
            connection.execute(
                """
                INSERT INTO investigations (
                    id, created_at, target_date, question, status,
                    analyst_model, reviewer_model, evidence_json
                ) VALUES (?, ?, ?, ?, 'running', ?, ?, ?)
                """,
                (
                    investigation_id,
                    created_at,
                    target_date.isoformat(),
                    question,
                    analyst_model,
                    reviewer_model,
                    self._encode(evidence),
                ),
            )
        return investigation_id

    def create_pipeline(
        self,
        target_date: date,
        question: str,
        analyst_model: str,
        reviewer_model: str,
        evidence: dict[str, Any],
    ) -> tuple[str, bool]:
        investigation_id = uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connection(initialize_schema=True) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT investigation_id
                FROM investigation_pipeline
                WHERE target_date = ? AND question = ?
                """,
                (target_date.isoformat(), question),
            ).fetchone()
            if existing is not None:
                return str(existing["investigation_id"]), False
            connection.execute(
                """
                INSERT INTO investigations (
                    id, created_at, target_date, question, status,
                    analyst_model, reviewer_model, evidence_json
                ) VALUES (?, ?, ?, ?, 'running', ?, ?, ?)
                """,
                (
                    investigation_id,
                    created_at,
                    target_date.isoformat(),
                    question,
                    analyst_model,
                    reviewer_model,
                    self._encode(evidence),
                ),
            )
            connection.execute(
                """
                INSERT INTO investigation_pipeline (
                    investigation_id, target_date, question, data_status,
                    analysis_status, review_status, created_at, updated_at
                ) VALUES (?, ?, ?, 'ready', 'open', 'open', ?, ?)
                """,
                (
                    investigation_id,
                    target_date.isoformat(),
                    question,
                    created_at,
                    created_at,
                ),
            )
        return investigation_id, True

    @staticmethod
    def _decode_pipeline_row(row: sqlite3.Row) -> dict[str, Any]:
        analysis_status = row["analysis_status"]
        review_status = row["review_status"]
        if review_status == "completed":
            status = "completed"
        elif analysis_status == "failed" or review_status == "failed":
            status = "failed"
        elif analysis_status == "waiting_vram" or review_status == "waiting_vram":
            status = "waiting_vram"
        elif analysis_status == "running" or review_status == "running":
            status = "running"
        else:
            status = "queued"
        return {
            "id": row["investigation_id"],
            "target_date": row["target_date"],
            "question": row["question"],
            "hypothesis_count": row["hypothesis_count"],
            "status": status,
            "data_status": row["data_status"],
            "analysis_status": analysis_status,
            "review_status": review_status,
            "analysis": json.loads(row["analyst_json"]) if row["analyst_json"] else None,
            "review": json.loads(row["reviewer_json"]) if row["reviewer_json"] else None,
            "error": row["error"] or row["investigation_error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _pipeline_select() -> str:
        return """
            SELECT p.*, i.analyst_json, i.reviewer_json,
                   i.error AS investigation_error,
                   (
                       SELECT COUNT(*) FROM hypotheses AS h
                       WHERE h.investigation_id = p.investigation_id
                   ) AS hypothesis_count
            FROM investigation_pipeline AS p
            JOIN investigations AS i ON i.id = p.investigation_id
        """

    def get_pipeline(self, investigation_id: str) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        with self._connection(initialize_schema=True) as connection:
            row = connection.execute(
                self._pipeline_select()
                + " WHERE p.investigation_id = ?",
                (investigation_id,),
            ).fetchone()
        return self._decode_pipeline_row(row) if row is not None else None

    def find_pipeline(
        self, target_date: date, question: str
    ) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        with self._connection(initialize_schema=True) as connection:
            row = connection.execute(
                self._pipeline_select()
                + " WHERE p.target_date = ? AND p.question = ?",
                (target_date.isoformat(), question),
            ).fetchone()
        return self._decode_pipeline_row(row) if row is not None else None

    def list_pipeline(
        self,
        start_date: date,
        end_date: date,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        if start_date > end_date:
            raise ValueError("start_date must be on or before end_date")
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if not self.path.is_file():
            return []
        with self._connection(initialize_schema=True) as connection:
            rows = connection.execute(
                self._pipeline_select()
                + """
                WHERE p.target_date BETWEEN ? AND ?
                ORDER BY p.target_date, p.created_at
                LIMIT ?
                """,
                (start_date.isoformat(), end_date.isoformat(), limit),
            ).fetchall()
        return [self._decode_pipeline_row(row) for row in rows]

    def next_pipeline(self) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        with self._connection(initialize_schema=True) as connection:
            row = connection.execute(
                self._pipeline_select()
                + """
                WHERE p.review_status != 'completed'
                ORDER BY p.target_date, p.created_at
                LIMIT 1
                """
            ).fetchone()
        return self._decode_pipeline_row(row) if row is not None else None

    def update_pipeline(
        self,
        investigation_id: str,
        *,
        analysis_status: str | None = None,
        review_status: str | None = None,
        reviewer_model: str | None = None,
        error: str | None = None,
        clear_error: bool = False,
    ) -> None:
        updates = []
        parameters: list[Any] = []
        if analysis_status is not None:
            updates.append("analysis_status = ?")
            parameters.append(analysis_status)
        if review_status is not None:
            updates.append("review_status = ?")
            parameters.append(review_status)
        if error is not None:
            updates.append("error = ?")
            parameters.append(error)
        elif clear_error:
            updates.append("error = NULL")
        if not updates:
            raise ValueError("At least one pipeline update is required.")
        updates.append("updated_at = ?")
        parameters.extend(
            (datetime.now(timezone.utc).isoformat(), investigation_id)
        )
        with self._connection(initialize_schema=True) as connection:
            cursor = connection.execute(
                f"""
                UPDATE investigation_pipeline
                SET {', '.join(updates)}
                WHERE investigation_id = ?
                """,
                tuple(parameters),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Pipeline job {investigation_id!r} does not exist.")
            if reviewer_model is not None:
                cursor = connection.execute(
                    "UPDATE investigations SET reviewer_model = ? WHERE id = ?",
                    (reviewer_model, investigation_id),
                )
                if cursor.rowcount != 1:
                    raise KeyError(f"Investigation {investigation_id!r} does not exist.")

    def complete_pipeline(
        self,
        investigation_id: str,
        analysis: dict[str, Any],
        review: dict[str, Any],
        hypotheses: list[dict[str, Any]],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connection(initialize_schema=True) as connection:
            row = connection.execute(
                """
                SELECT target_date FROM investigation_pipeline
                WHERE investigation_id = ?
                """,
                (investigation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Pipeline job {investigation_id!r} does not exist.")
            cursor = connection.execute(
                """
                UPDATE investigations
                SET analyst_json = ?, reviewer_json = ?,
                    status = 'completed', error = NULL
                WHERE id = ?
                """,
                (
                    self._encode(analysis),
                    self._encode(review),
                    investigation_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Investigation {investigation_id!r} does not exist.")
            connection.execute(
                """
                UPDATE investigation_pipeline
                SET analysis_status = 'completed', review_status = 'completed',
                    error = NULL, updated_at = ?
                WHERE investigation_id = ?
                """,
                (now, investigation_id),
            )
            verdict = review["verdict"]
            for index, hypothesis in enumerate(hypotheses):
                connection.execute(
                    """
                    INSERT OR IGNORE INTO hypotheses (
                        investigation_id, target_date, hypothesis_index, claim,
                        evidence_refs_json, alternatives_json, proposed_test,
                        investigation_verdict, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        investigation_id,
                        row["target_date"],
                        index,
                        hypothesis["claim"],
                        self._encode(hypothesis.get("evidence_refs", [])),
                        self._encode(hypothesis.get("alternatives", [])),
                        hypothesis["proposed_test"],
                        verdict,
                        now,
                    ),
                )

    def hypothesis_memory(
        self, limit: int = 40, *, before_date: date | None = None
    ) -> list[dict[str, Any]]:
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        if not self.path.is_file():
            return []
        with self._connection(initialize_schema=True) as connection:
            query = """
                SELECT target_date, claim, evidence_refs_json,
                       alternatives_json, proposed_test, investigation_verdict
                FROM hypotheses
            """
            parameters: list[Any] = []
            if before_date is not None:
                query += " WHERE target_date < ?"
                parameters.append(before_date.isoformat())
            query += " ORDER BY target_date DESC, id DESC LIMIT ?"
            parameters.append(limit)
            rows = connection.execute(query, tuple(parameters)).fetchall()
        return [
            {
                "target_date": row["target_date"],
                "claim": row["claim"],
                "evidence_refs": json.loads(row["evidence_refs_json"]),
                "alternatives": json.loads(row["alternatives_json"]),
                "proposed_test": row["proposed_test"],
                "investigation_verdict": row["investigation_verdict"],
            }
            for row in reversed(rows)
        ]

    def recover_interrupted_pipeline(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connection(initialize_schema=True) as connection:
            connection.execute(
                """
                UPDATE investigation_pipeline
                SET analysis_status = 'open', updated_at = ?
                WHERE analysis_status = 'running'
                """,
                (now,),
            )
            connection.execute(
                """
                UPDATE investigation_pipeline
                SET review_status = 'open', updated_at = ?
                WHERE review_status = 'running' AND analysis_status = 'completed'
                """,
                (now,),
            )
            connection.execute(
                """
                UPDATE investigations
                SET status = 'running', error = NULL
                WHERE id IN (
                    SELECT investigation_id FROM investigation_pipeline
                    WHERE analysis_status = 'open' OR review_status = 'open'
                )
                """
            )

    def retry_failed_pipeline(self) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connection(initialize_schema=True) as connection:
            rows = connection.execute(
                """
                SELECT investigation_id, analysis_status, review_status
                FROM investigation_pipeline
                WHERE analysis_status = 'failed' OR review_status = 'failed'
                """
            ).fetchall()
            for row in rows:
                analysis_status = (
                    "open" if row["analysis_status"] == "failed" else "completed"
                )
                review_status = "open"
                connection.execute(
                    """
                    UPDATE investigation_pipeline
                    SET analysis_status = ?, review_status = ?, error = NULL,
                        updated_at = ?
                    WHERE investigation_id = ?
                    """,
                    (
                        analysis_status,
                        review_status,
                        now,
                        row["investigation_id"],
                    ),
                )
                connection.execute(
                    """
                    UPDATE investigations
                    SET status = 'running', error = NULL
                    WHERE id = ?
                    """,
                    (row["investigation_id"],),
                )
            return len(rows)

    def save_analysis(self, investigation_id: str, analysis: dict[str, Any]) -> None:
        self._update(
            investigation_id,
            "UPDATE investigations SET analyst_json = ? WHERE id = ?",
            (self._encode(analysis), investigation_id),
        )

    def update_evidence(
        self, investigation_id: str, evidence: dict[str, Any]
    ) -> None:
        self._update(
            investigation_id,
            "UPDATE investigations SET evidence_json = ? WHERE id = ?",
            (self._encode(evidence), investigation_id),
        )

    def complete(
        self,
        investigation_id: str,
        analysis: dict[str, Any],
        review: dict[str, Any],
    ) -> None:
        self._update(
            investigation_id,
            """
            UPDATE investigations
            SET analyst_json = ?, reviewer_json = ?, status = 'completed', error = NULL
            WHERE id = ?
            """,
            (self._encode(analysis), self._encode(review), investigation_id),
        )

    def fail(self, investigation_id: str, error: str) -> None:
        self._update(
            investigation_id,
            "UPDATE investigations SET status = 'failed', error = ? WHERE id = ?",
            (error, investigation_id),
        )

    def _update(
        self, investigation_id: str, statement: str, parameters: tuple[Any, ...]
    ) -> None:
        with self._connection() as connection:
            cursor = connection.execute(statement, parameters)
            if cursor.rowcount != 1:
                raise KeyError(f"Investigation {investigation_id!r} does not exist.")

    def get(self, investigation_id: str) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM investigations WHERE id = ?",
                (investigation_id,),
            ).fetchone()
        return (
            self._decode_record(row, include_evidence=True)
            if row is not None
            else None
        )

    def list_for_day(self, target_date: date, limit: int = 20) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if not self.path.is_file():
            return []
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM investigations
                WHERE target_date = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (target_date.isoformat(), limit),
            ).fetchall()
        return [
            self._decode_record(row, include_evidence=False)
            for row in rows
        ]
