from __future__ import annotations

import hashlib
import uuid

from ..config import get_settings
from ..security import secret_box


class AssetStore:
    def put(self, owner_id: str, data: bytes, *, suffix: str = ".bin") -> tuple[str, str]:
        key = f"{owner_id}/{uuid.uuid4().hex}{suffix}.enc"
        target = get_settings().assets_dir / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(secret_box.encrypt(data, aad=key.encode()))
        target.chmod(0o600)
        return key, hashlib.sha256(data).hexdigest()

    def get(self, key: str) -> bytes:
        target = (get_settings().assets_dir / key).resolve()
        root = get_settings().assets_dir.resolve()
        if not target.is_relative_to(root):
            raise ValueError("Invalid asset key")
        return secret_box.decrypt(target.read_bytes(), aad=key.encode())

    def delete(self, key: str) -> None:
        target = (get_settings().assets_dir / key).resolve()
        root = get_settings().assets_dir.resolve()
        if target.is_relative_to(root):
            target.unlink(missing_ok=True)


asset_store = AssetStore()
