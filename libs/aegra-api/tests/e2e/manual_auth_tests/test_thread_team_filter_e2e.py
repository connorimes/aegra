"""Handler filters must scope by-id thread routes (issue #485).

Reproduces the report directly: two callers share one `user.identity` but carry
different teams. The SQL `user_id` predicate cannot separate them — only the
handler's filter can. Before the fix these routes discarded that filter, so the
second caller could read and delete the first caller's threads by id.
"""

import httpx
import pytest

from aegra_api.settings import settings
from tests.e2e._utils import elog

pytestmark = [pytest.mark.e2e, pytest.mark.auth_only, pytest.mark.asyncio]

BASE_URL = settings.app.SERVER_URL
IDENTITY = "carol"


def _headers(team_id: str) -> dict[str, str]:
    """Same identity, different team — the exact shape from the issue."""
    return {"Authorization": f"Bearer mock-jwt-{IDENTITY}-user-{team_id}"}


async def _create_thread(client: httpx.AsyncClient, team_id: str) -> str:
    resp = await client.post("/threads", json={"metadata": {}}, headers=_headers(team_id))
    assert resp.status_code in (200, 201), resp.text
    thread = resp.json()
    assert thread["metadata"]["team_id"] == team_id, "create handler should inject team_id"
    return thread["thread_id"]


@pytest.fixture
async def client():
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30.0) as c:
        yield c


class TestByIdRoutesRespectTeamFilter:
    async def test_get_thread_from_other_team_returns_404(self, client: httpx.AsyncClient) -> None:
        thread_id = await _create_thread(client, "teamA")

        resp = await client.get(f"/threads/{thread_id}", headers=_headers("teamB"))

        elog("cross-team get", {"thread_id": thread_id, "status": resp.status_code})
        assert resp.status_code == 404, f"teamB read a teamA thread by id under the same identity: {resp.text}"

    async def test_get_thread_from_own_team_still_works(self, client: httpx.AsyncClient) -> None:
        thread_id = await _create_thread(client, "teamA")

        resp = await client.get(f"/threads/{thread_id}", headers=_headers("teamA"))

        assert resp.status_code == 200, resp.text
        assert resp.json()["thread_id"] == thread_id

    async def test_delete_thread_from_other_team_returns_404(self, client: httpx.AsyncClient) -> None:
        thread_id = await _create_thread(client, "teamA")

        resp = await client.delete(f"/threads/{thread_id}", headers=_headers("teamB"))

        elog("cross-team delete", {"thread_id": thread_id, "status": resp.status_code})
        assert resp.status_code == 404, f"teamB deleted a teamA thread by id: {resp.text}"

        # The thread must survive the rejected delete.
        still_there = await client.get(f"/threads/{thread_id}", headers=_headers("teamA"))
        assert still_there.status_code == 200, "thread was destroyed by an unauthorized delete"

    async def test_update_thread_from_other_team_returns_404(self, client: httpx.AsyncClient) -> None:
        thread_id = await _create_thread(client, "teamA")

        resp = await client.patch(
            f"/threads/{thread_id}",
            json={"metadata": {"hijacked": True}},
            headers=_headers("teamB"),
        )

        assert resp.status_code == 404, f"teamB updated a teamA thread by id: {resp.text}"


class TestListAndSearchRespectTeamFilter:
    async def test_list_excludes_other_team_threads(self, client: httpx.AsyncClient) -> None:
        team_a_thread = await _create_thread(client, "teamA")
        team_b_thread = await _create_thread(client, "teamB")

        resp = await client.get("/threads", headers=_headers("teamA"))
        assert resp.status_code == 200, resp.text

        ids = {t["thread_id"] for t in resp.json()["threads"]}
        assert team_a_thread in ids, "teamA should see its own thread"
        assert team_b_thread not in ids, "GET /threads leaked a teamB thread"

    async def test_search_excludes_other_team_threads(self, client: httpx.AsyncClient) -> None:
        team_a_thread = await _create_thread(client, "teamA")
        team_b_thread = await _create_thread(client, "teamB")

        resp = await client.post("/threads/search", json={"limit": 100}, headers=_headers("teamA"))
        assert resp.status_code == 200, resp.text

        ids = {t["thread_id"] for t in resp.json()}
        assert team_a_thread in ids, "teamA should see its own thread"
        assert team_b_thread not in ids, "POST /threads/search leaked a teamB thread"
