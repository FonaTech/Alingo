#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from alingo.migrations import LATEST_VERSION, migrate_database


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate the local Alingo SQLite database")
    parser.add_argument("database", type=Path, nargs="?", default=Path("data/alingo.db"))
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()
    changes, backup_path = migrate_database(args.database, backup=not args.no_backup)
    if backup_path:
        print(f"Database backup: {backup_path}")
    if changes:
        print(f"Migrated to schema version {LATEST_VERSION}: {', '.join(changes)}")
    else:
        print(f"Database schema is current (version {LATEST_VERSION})")


if __name__ == "__main__":
    main()
