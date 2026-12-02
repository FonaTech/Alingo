from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .. import __version__
from ..config import get_settings


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_backup() -> Path:
    settings = get_settings()
    backup_dir = settings.data_dir / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive = backup_dir / f"alingo-backup-{timestamp}.tar.gz"
    with tempfile.TemporaryDirectory(dir=settings.data_dir / "tmp") as directory:
        staging = Path(directory) / "alingo-backup"
        staging.mkdir()
        source_db = sqlite3.connect(settings.data_dir / "alingo.db")
        snapshot_db = sqlite3.connect(staging / "alingo.db")
        try:
            source_db.backup(snapshot_db)
        finally:
            snapshot_db.close()
            source_db.close()
        source_assets = settings.assets_dir
        if source_assets.exists():
            shutil.copytree(source_assets, staging / "assets")
        manifest = {
            "format": 1,
            "alingo_version": __version__,
            "created_at": datetime.now(UTC).isoformat(),
            "host_bound_encryption": True,
            "database_sha256": _sha256(staging / "alingo.db"),
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with tarfile.open(archive, "w:gz") as target:
            target.add(staging, arcname="alingo-backup")
    return archive


def _validate_members(archive: tarfile.TarFile) -> None:
    for member in archive.getmembers():
        path = Path(member.name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Backup contains an unsafe path")
        if not path.parts or path.parts[0] != "alingo-backup":
            raise ValueError("Backup has an invalid root directory")
        if member.issym() or member.islnk():
            raise ValueError("Backup links are not allowed")


def _validate_database(path: Path, expected_hash: str) -> None:
    if not path.is_file() or _sha256(path) != expected_hash:
        raise ValueError("Backup database checksum mismatch")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()
        if not integrity or integrity[0] != "ok":
            raise ValueError("Backup database failed its integrity check")
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if not {"users", "conversations", "messages", "providers"}.issubset(tables):
            raise ValueError("Backup database is not an Alingo database")
    finally:
        connection.close()


def restore_backup(archive_path: Path) -> None:
    settings = get_settings()
    with tempfile.TemporaryDirectory(dir=settings.data_dir / "tmp") as directory:
        extracted = Path(directory) / "extracted"
        extracted.mkdir()
        with tarfile.open(archive_path, "r:gz") as archive:
            _validate_members(archive)
            archive.extractall(extracted, filter="data")
        root = extracted / "alingo-backup"
        manifest_path = root / "manifest.json"
        database_path = root / "alingo.db"
        if not manifest_path.is_file():
            raise ValueError("Backup manifest is missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != 1:
            raise ValueError("Unsupported backup format")
        _validate_database(database_path, str(manifest.get("database_sha256", "")))

        current_assets = settings.assets_dir
        restored_assets = root / "assets"
        rollback_assets = settings.data_dir / ".assets-before-restore"
        if rollback_assets.exists():
            shutil.rmtree(rollback_assets)
        if current_assets.exists():
            current_assets.rename(rollback_assets)
        try:
            if restored_assets.exists():
                shutil.copytree(restored_assets, current_assets)
            else:
                current_assets.mkdir(parents=True, exist_ok=True)
            source = sqlite3.connect(database_path)
            target = sqlite3.connect(settings.data_dir / "alingo.db")
            try:
                source.backup(target)
            finally:
                target.close()
                source.close()
        except Exception:
            if current_assets.exists():
                shutil.rmtree(current_assets)
            if rollback_assets.exists():
                rollback_assets.rename(current_assets)
            raise
        finally:
            if rollback_assets.exists():
                shutil.rmtree(rollback_assets)
