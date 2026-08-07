"""Auth handler filters must reach every thread query (issues #485, #490).

A handler that returns a filter dict scopes access. These tests compile the
statement each route hands the session and assert the filter is present as a
JSONB predicate — the filter being dispatched but dropped is the bug.
"""

from typing import Any

import pytest
from fastapi import HTTPException
from sqlalchemy.dialects import postgresql

from aegra_api.api import threads as threads_module
from aegra_api.models import ThreadSearchRequest, ThreadUpdate
from aegra_api.models.auth import User
from tests.fixtures.database import DummySessionBase
from tests.fixtures.test_helpers import DummyThread

ORG_FILTER: dict[str, Any] = {"metadata": {"org_id": "org-1"}}


def _thread_row(thread_id: str = "t1", user_id: str = "test-user") -> DummyThread:
    thread = DummyThread(thread_id, "idle", {"org_id": "org-1"}, user_id)
    thread.metadata_json = {"org_id": "org-1"}
    return thread


class CapturingSession(DummySessionBase):
    """Records every statement so tests can inspect the compiled WHERE clause."""

    def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
        self.row = row
        self.rows = rows if rows is not None else []
        self.statements: list[Any] = []
        self.deleted: list[Any] = []

    async def scalar(self, stmt: Any) -> Any:
        self.statements.append(stmt)
        return self.row

    async def scalars(self, stmt: Any) -> Any:
        self.statements.append(stmt)
        rows = self.rows

        class Result:
            def all(self_inner) -> list[Any]:
                return rows

        return Result()

    async def delete(self, obj: Any) -> None:
        self.deleted.append(obj)

    async def refresh(self, _obj: Any) -> None:
        return None


def _sql(stmt: Any) -> str:
    return str(stmt.compile(dialect=postgresql.dialect()))


def _assert_org_filter_applied(session: CapturingSession) -> None:
    """The metadata containment predicate must be in the first query issued."""
    assert session.statements, "route issued no query"
    sql = _sql(session.statements[0])
    assert "@>" in sql, f"handler filter missing from query:\n{sql}"
    assert "metadata" in sql


@pytest.fixture
def user() -> User:
    return User(identity="test-user", display_name="Test User", org_id="org-1")


@pytest.fixture
def patched_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every dispatch returns an org-scoping filter."""

    async def fake_handle_event(_ctx: Any, _value: Any) -> dict[str, Any]:
        return ORG_FILTER

    monkeypatch.setattr(threads_module, "handle_event", fake_handle_event)


@pytest.mark.usefixtures("patched_handler")
class TestFilterReachesQuery:
    async def test_get_thread_applies_handler_filter(self, user: User) -> None:
        session = CapturingSession(row=_thread_row())
        await threads_module.get_thread("t1", user=user, session=session)
        _assert_org_filter_applied(session)

    async def test_delete_thread_applies_handler_filter(self, user: User) -> None:
        session = CapturingSession(row=_thread_row())
        await threads_module.delete_thread("t1", user=user, session=session)
        _assert_org_filter_applied(session)

    async def test_list_threads_applies_handler_filter(self, user: User) -> None:
        session = CapturingSession(rows=[])
        await threads_module.list_threads(user=user, session=session)
        _assert_org_filter_applied(session)

    async def test_search_threads_applies_handler_filter(self, user: User) -> None:
        session = CapturingSession(rows=[])
        await threads_module.search_threads(ThreadSearchRequest(), user=user, session=session)
        _assert_org_filter_applied(session)

    async def test_update_thread_applies_handler_filter(self, user: User) -> None:
        session = CapturingSession(row=_thread_row())
        await threads_module.update_thread("t1", ThreadUpdate(metadata={"note": "x"}), user=user, session=session)
        _assert_org_filter_applied(session)


@pytest.mark.usefixtures("patched_handler")
class TestFilterExcludesRow:
    """When the filter excludes the row the query returns nothing -> 404."""

    async def test_get_thread_404_when_filter_excludes(self, user: User) -> None:
        session = CapturingSession(row=None)
        with pytest.raises(HTTPException) as exc:
            await threads_module.get_thread("t1", user=user, session=session)
        assert exc.value.status_code == 404

    async def test_delete_thread_404_when_filter_excludes(self, user: User) -> None:
        session = CapturingSession(row=None)
        with pytest.raises(HTTPException) as exc:
            await threads_module.delete_thread("t1", user=user, session=session)
        assert exc.value.status_code == 404


class TestOperatorFilters:
    """#490: operators must compile, not be treated as literal metadata keys."""

    async def test_search_compiles_or_filter(self, user: User, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_handle_event(_ctx: Any, _value: Any) -> dict[str, Any]:
            return {"$or": [{"org_id": "org-1"}, {"shared": True}]}

        monkeypatch.setattr(threads_module, "handle_event", fake_handle_event)
        session = CapturingSession(rows=[])
        await threads_module.search_threads(ThreadSearchRequest(), user=user, session=session)

        sql = _sql(session.statements[0])
        assert " OR " in sql, f"$or was not compiled:\n{sql}"

    async def test_search_compiles_flat_filter(self, user: User, monkeypatch: pytest.MonkeyPatch) -> None:
        """The documented flat shape (no metadata envelope) must not be dropped."""

        async def fake_handle_event(_ctx: Any, _value: Any) -> dict[str, Any]:
            return {"owner": "u1"}

        monkeypatch.setattr(threads_module, "handle_event", fake_handle_event)
        session = CapturingSession(rows=[])
        await threads_module.search_threads(ThreadSearchRequest(), user=user, session=session)

        assert "@>" in _sql(session.statements[0])


class TestNoHandlerIsUnchanged:
    """Default-allow: no handler filter means no extra predicate."""

    async def test_get_thread_without_filter_still_scopes_by_user(
        self, user: User, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fake_handle_event(_ctx: Any, _value: Any) -> None:
            return None

        monkeypatch.setattr(threads_module, "handle_event", fake_handle_event)
        session = CapturingSession(row=_thread_row())
        await threads_module.get_thread("t1", user=user, session=session)

        sql = _sql(session.statements[0])
        assert "user_id" in sql
        assert "@>" not in sql
