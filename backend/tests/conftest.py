from __future__ import annotations

import os
import tempfile

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

TEST_DATA_DIR = tempfile.mkdtemp(prefix="alingo-test-")
os.environ["ALINGO_DATA_DIR"] = TEST_DATA_DIR
os.environ["ALINGO_ENV"] = "test"
os.environ["ALINGO_COOKIE_SECURE"] = "false"


@pytest.fixture(scope="session", autouse=True)
def test_environment():
    return TEST_DATA_DIR


@pytest_asyncio.fixture
async def client(test_environment):
    from alingo.db import engine, init_db
    from alingo.main import app

    await engine.dispose()
    database = os.path.join(test_environment, "alingo.db")
    for suffix in ("", "-wal", "-shm"):
        try:
            os.unlink(database + suffix)
        except FileNotFoundError:
            pass
    await init_db()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as instance:
        yield instance
