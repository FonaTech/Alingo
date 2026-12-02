from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

LATEST_VERSION = 7


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(f'PRAGMA table_info("{table}")')}


def _tables(connection: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def _add_column(connection: sqlite3.Connection, table: str, name: str, declaration: str) -> bool:
    if name in _columns(connection, table):
        return False
    connection.execute(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {declaration}')
    return True


def _create_backup(source: sqlite3.Connection, database: Path) -> Path:
    backup_dir = database.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = backup_dir / f"alingo-pre-migration-v{LATEST_VERSION}-{stamp}.db"
    with sqlite3.connect(target) as destination:
        source.backup(destination)
    target.chmod(0o600)
    return target


def migrate_database(database: Path, *, backup: bool = True) -> tuple[list[str], Path | None]:
    database = database.resolve()
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database, timeout=30)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=30000")
    try:
        current = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if current > LATEST_VERSION:
            raise RuntimeError(
                f"Database version {current} is newer than this Alingo build "
                f"(supports {LATEST_VERSION})"
            )
        if current == LATEST_VERSION:
            return [], None

        backup_path = (
            _create_backup(connection, database) if database.stat().st_size and backup else None
        )
        changes: list[str] = []
        existing_tables = _tables(connection)
        with connection:
            if "users" in existing_tables and _add_column(
                connection, "users", "pipeline_models", "JSON NOT NULL DEFAULT '{}'"
            ):
                changes.append("users.pipeline_models")
            if "conversations" in existing_tables and _add_column(
                connection,
                "conversations",
                "summary_message_count",
                "INTEGER NOT NULL DEFAULT 0",
            ):
                changes.append("conversations.summary_message_count")
            if "messages" in existing_tables and _add_column(
                connection, "messages", "speaker_label", "VARCHAR(120)"
            ):
                changes.append("messages.speaker_label")
            if "knowledge_chunks" in existing_tables and _add_column(
                connection, "knowledge_chunks", "embedding_model", "VARCHAR(1000)"
            ):
                changes.append("knowledge_chunks.embedding_model")
            if "voice_profiles" in existing_tables:
                if _add_column(connection, "voice_profiles", "verification_score", "FLOAT"):
                    changes.append("voice_profiles.verification_score")
                if _add_column(connection, "voice_profiles", "speaker_model", "VARCHAR(255)"):
                    changes.append("voice_profiles.speaker_model")

            if {"conversations", "users"}.issubset(existing_tables):
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS room_speakers (
                        id VARCHAR(36) NOT NULL PRIMARY KEY,
                        conversation_id VARCHAR(36) NOT NULL,
                        label VARCHAR(120) NOT NULL,
                        linked_user_id VARCHAR(36),
                        embedding_ciphertext BLOB NOT NULL,
                        embedding_model VARCHAR(1000),
                        sample_count INTEGER NOT NULL DEFAULT 1,
                        created_at DATETIME NOT NULL,
                        updated_at DATETIME NOT NULL,
                        FOREIGN KEY(conversation_id) REFERENCES conversations (id)
                            ON DELETE CASCADE,
                        FOREIGN KEY(linked_user_id) REFERENCES users (id) ON DELETE SET NULL,
                        UNIQUE (conversation_id, label)
                    )
                    """
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS ix_room_speakers_conversation_id "
                    "ON room_speakers (conversation_id)"
                )
                if _add_column(connection, "room_speakers", "embedding_model", "VARCHAR(1000)"):
                    changes.append("room_speakers.embedding_model")
                for field in ("display_name", "role_name", "identity_hint"):
                    if _add_column(connection, "room_speakers", field, "VARCHAR(120)"):
                        changes.append(f"room_speakers.{field}")
                if _add_column(
                    connection, "room_speakers", "embedding_examples_ciphertext", "BLOB"
                ):
                    changes.append("room_speakers.embedding_examples_ciphertext")
                if "messages" in existing_tables and _add_column(
                    connection,
                    "messages",
                    "speaker_id",
                    "VARCHAR(36) REFERENCES room_speakers(id) ON DELETE SET NULL",
                ):
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS ix_messages_speaker_id ON messages(speaker_id)"
                    )
                    if "conversation_id" in _columns(connection, "messages"):
                        connection.execute("""
                        UPDATE messages
                        SET speaker_id = (
                            SELECT id FROM room_speakers
                            WHERE conversation_id = messages.conversation_id
                              AND label = messages.speaker_label
                        )
                        WHERE speaker_label IS NOT NULL
                        """)
                    changes.append("messages.speaker_id")
                changes.append("room_speakers (ensured)")
            if "messages" in existing_tables:
                for field, declaration in {
                    "meeting_import_id": (
                        "VARCHAR(36) REFERENCES meeting_imports(id) ON DELETE SET NULL"
                    ),
                    "audio_start_ms": "INTEGER",
                    "audio_end_ms": "INTEGER",
                    "capture_mode": "VARCHAR(16)",
                    "capture_source": "VARCHAR(120)",
                    "overlap_separated": "BOOLEAN NOT NULL DEFAULT 0",
                    "superseded_at": "DATETIME",
                }.items():
                    if _add_column(connection, "messages", field, declaration):
                        changes.append(f"messages.{field}")
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS ix_messages_meeting_import_id "
                    "ON messages (meeting_import_id)"
                )
            connection.execute(f"PRAGMA user_version={LATEST_VERSION}")
        return changes, backup_path
    finally:
        connection.close()
