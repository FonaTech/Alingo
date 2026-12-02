from __future__ import annotations

import sqlite3

from alingo.migrations import LATEST_VERSION, migrate_database


def test_legacy_database_migrates_with_backup(tmp_path):
    database = tmp_path / "alingo.db"
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE users (id VARCHAR(36) PRIMARY KEY);
            CREATE TABLE conversations (id VARCHAR(36) PRIMARY KEY);
            CREATE TABLE messages (id VARCHAR(36) PRIMARY KEY);
            CREATE TABLE voice_profiles (id VARCHAR(36) PRIMARY KEY);
            """
        )

    changes, backup = migrate_database(database)

    assert backup and backup.is_file()
    assert "conversations.summary_message_count" in changes
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == LATEST_VERSION
        conversation_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(conversations)")
        }
        message_columns = {row[1] for row in connection.execute("PRAGMA table_info(messages)")}
        voice_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(voice_profiles)")
        }
        user_columns = {row[1] for row in connection.execute("PRAGMA table_info(users)")}
        assert "pipeline_models" in user_columns
        assert "summary_message_count" in conversation_columns
        assert "speaker_label" in message_columns
        assert {"verification_score", "speaker_model"} <= voice_columns
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_speakers'"
        ).fetchone()
        room_speaker_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(room_speakers)")
        }
        assert "embedding_model" in room_speaker_columns

    second_changes, second_backup = migrate_database(database)
    assert second_changes == []
    assert second_backup is None
