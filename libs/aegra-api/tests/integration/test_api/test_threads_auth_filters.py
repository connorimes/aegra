"""HTTP-level checks that handler filters scope thread routes (#485, #490).

The unit suite asserts the filter reaches the SQL; these assert the status code
a caller actually sees when the filter excludes the row.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from aegra_api.api import threads as threads_module
from aegra_api.core.orm import get_session as core_get_session
from tests.fixtures.clients import create_test_app, make_client
from tests.fixtures.database import DummySessionBase, override_get_session_dep
from tests.fixtures.test_helpers import DummyThread

ORG_FILTER: dict[str, Any] = {"metadata": {"org_id": "org-1"}}


class FilteredSession(DummySessionBase):
    """Stands in for Postgres applying the filter: excluded rows simply vanish."""

    def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
        self.row = row
        self.rows = rows if rows is not None else []
        self.statements: list[Any] = []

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

    async def delete(self, _obj: Any) -> None:
        return None

    async def refresh(self, _obj: Any) -> None:
        return None


def _thread_row() -> DummyThread:
    thread = DummyThread("t1", "idle", {"org_id": "org-1"}, "test-user")
    thread.metadata_json = {"org_id": "org-1"}
    return thread


def _client(session: FilteredSession) -> TestClient:
    app = create_test_app(include_runs=False, include_threads=True)
    app.dependency_overrides[core_get_session] = override_get_session_dep(lambda: session)
    return make_client(app)


@pytest.fixture(autouse=True)
def scoping_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_handle_event(_ctx: Any, _value: Any) -> dict[str, Any]:
        return ORG_FILTER

    monkeypatch.setattr(threads_module, "handle_event", fake_handle_event)


class TestExcludedRowsReturn404:
    def test_get_returns_404_when_filter_excludes_thread(self) -> None:
        client = _client(FilteredSession(row=None))
        assert client.get("/threads/t1").status_code == 404

    def test_delete_returns_404_when_filter_excludes_thread(self) -> None:
        client = _client(FilteredSession(row=None))
        assert client.delete("/threads/t1").status_code == 404

    def test_patch_returns_404_when_filter_excludes_thread(self) -> None:
        client = _client(FilteredSession(row=None))
        resp = client.patch("/threads/t1", json={"metadata": {"x": 1}})
        assert resp.status_code == 404


class TestIncludedRowsStillServed:
    def test_get_returns_thread_when_filter_matches(self) -> None:
        client = _client(FilteredSession(row=_thread_row()))
        resp = client.get("/threads/t1")
        assert resp.status_code == 200
        assert resp.json()["thread_id"] == "t1"

    def test_list_returns_matching_threads(self) -> None:
        client = _client(FilteredSession(rows=[_thread_row()]))
        resp = client.get("/threads")
        assert resp.status_code == 200
        assert [t["thread_id"] for t in resp.json()["threads"]] == ["t1"]

    def test_search_returns_matching_threads(self) -> None:
        client = _client(FilteredSession(rows=[_thread_row()]))
        resp = client.post("/threads/search", json={})
        assert resp.status_code == 200
        assert [t["thread_id"] for t in resp.json()] == ["t1"]
