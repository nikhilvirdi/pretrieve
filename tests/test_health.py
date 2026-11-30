from asyncio import run

from httpx import ASGITransport, AsyncClient, Response

from app.main import app


def test_health_without_external_credentials() -> None:
    async def get_health() -> Response:
        async with app.router.lifespan_context(app):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                return await client.get("/health")

    response = run(get_health())

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
