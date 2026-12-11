import httpx

from serviceline.api import app


async def test_call_over_http_books_a_job():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.get("/healthz")).json()["ok"]
        start = (await c.post("/v1/calls", json={"tenant_id": "demo_hvac"})).json()
        cid = start["call_id"]
        for text in ["Hi, my AC stopped cooling.", "85004", "It's Sam Rivera", "602-555-0142", "tomorrow morning"]:
            r = (await c.post(f"/v1/calls/{cid}/turn", json={"text": text})).json()
        assert r["stage"] == "offered"
        done = (await c.post(f"/v1/calls/{cid}/turn", json={"text": "Yes, that works."})).json()
        assert done["outcome"] == "booked" and done["job_id"]
        assert any(j["id"] == done["job_id"] for j in (await c.get("/v1/jobs")).json())
        assert (await c.post(f"/v1/calls/{cid}/turn", json={"text": "hello?"})).status_code == 409


async def test_unknown_tenant_404():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.post("/v1/calls", json={"tenant_id": "nope"})).status_code == 404
