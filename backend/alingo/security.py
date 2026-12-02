from __future__ import annotations

import base64
import hashlib
import os
import secrets
import subprocess
from datetime import timedelta

from argon2 import PasswordHasher
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .config import get_settings
from .models import utcnow

password_hasher = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4)


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return password_hasher.verify(password_hash, password)
    except Exception:
        return False


def new_token() -> str:
    return secrets.token_urlsafe(40)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def session_expiry():
    return utcnow() + timedelta(days=get_settings().session_days)


class SecretBox:
    service = "dev.alingo.master-key"
    account = "alingo"

    def __init__(self) -> None:
        self._key = self._load_key()
        self._aes = AESGCM(self._key)

    def _load_key(self) -> bytes:
        settings = get_settings()
        if os.uname().sysname == "Darwin" and settings.env != "test":
            found = subprocess.run(
                [
                    "/usr/bin/security",
                    "find-generic-password",
                    "-s",
                    self.service,
                    "-a",
                    self.account,
                    "-w",
                ],
                capture_output=True,
                check=False,
            )
            if found.returncode == 0 and found.stdout.strip():
                return base64.urlsafe_b64decode(found.stdout.strip())
            key = AESGCM.generate_key(bit_length=256)
            subprocess.run(
                [
                    "/usr/bin/security",
                    "add-generic-password",
                    "-U",
                    "-s",
                    self.service,
                    "-a",
                    self.account,
                    "-w",
                    base64.urlsafe_b64encode(key).decode(),
                ],
                capture_output=True,
                check=False,
            )
            return key

        key_path = settings.data_dir / ".master-key"
        if key_path.exists():
            return base64.urlsafe_b64decode(key_path.read_bytes())
        key = AESGCM.generate_key(bit_length=256)
        key_path.write_bytes(base64.urlsafe_b64encode(key))
        key_path.chmod(0o600)
        return key

    def encrypt(self, value: str | bytes, *, aad: bytes = b"alingo") -> bytes:
        raw = value.encode() if isinstance(value, str) else value
        nonce = os.urandom(12)
        return nonce + self._aes.encrypt(nonce, raw, aad)

    def decrypt(self, value: bytes, *, aad: bytes = b"alingo") -> bytes:
        return self._aes.decrypt(value[:12], value[12:], aad)


secret_box = SecretBox()
