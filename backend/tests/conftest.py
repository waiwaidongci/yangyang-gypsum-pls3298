import os
import sys
import tempfile
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

_DB_FD, _DB_PATH = tempfile.mkstemp(suffix=".db")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_DB_PATH}")
os.environ.setdefault("SEED_DEMO", "false")
os.environ.setdefault("JWT_SECRET", "test-secret")

from fastapi.testclient import TestClient  # noqa: E402

from migrations import bootstrap as bootstrap_module  # noqa: E402
from migrations.bootstrap import bootstrap  # noqa: E402
from src.config import database as db_config  # noqa: E402
from src.config.database import Session  # noqa: E402
from src.domain.fixtures import demo_rows  # noqa: E402
from src.main import app  # noqa: E402
from src.services import queue  # noqa: E402


class _FakeRedis:
    def pipeline(self):
        class _Pipe:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def lpush(self, key, value):
                return self

            def ltrim(self, key, start, end):
                return self

            def execute(self):
                return []

        return _Pipe()

    def ping(self):
        return True

    def brpop(self, key, timeout=0):
        return None


@pytest.fixture(autouse=True)
def fresh_database():
    """Each test gets a fresh temporary SQLite so accounts and runs never bleed."""
    fd, path = tempfile.mkstemp(suffix=".db")
    engine = db_config.create_engine(f"sqlite:///{path}")
    db_config.engine = engine
    bootstrap_module.engine = engine
    db_config.Session.configure(bind=engine)
    bootstrap()
    queue.redis_client = _FakeRedis()
    yield
    engine.dispose()
    os.close(fd)
    os.unlink(path)


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def session():
    with Session() as db:
        yield db


@pytest.fixture
def demo_csv():
    from src.domain.settings import COLUMNS
    from src.utils.csv_files import write_rows
    return write_rows(list(COLUMNS), demo_rows())


@pytest.fixture
def tokens():
    from src.constants.workflow import Role
    from src.models.account import Account
    from src.utils.security import hash_password, token_for
    result = {}
    with Session.begin() as session:
        for role in Role:
            account = Account(email=f"{role.value}@t.local", role=role,
                              password_hash=hash_password("pw-123456"))
            session.add(account)
            session.flush()
            result[role.value] = token_for(account.id)
    return result


@pytest.fixture
def auth(tokens):
    return lambda role: {"Authorization": f"Bearer {tokens[role]}"}
