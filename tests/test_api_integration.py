from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

from shoppilot.api.app import create_app
from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.session import get_db_session
from shoppilot.db.snapshot import compute_db_state_hash

RESET = "/api/debug/reset-seed"
SEED = {"seed_file": "demo_base.yaml"}


@pytest.fixture(autouse=True)
def isolate_checkpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SHOPPILOT_CHECKPOINT_DB_PATH", str(tmp_path / "checkpoints.db"))


@pytest.fixture
def client(tmp_db_url: str) -> Iterator[TestClient]:
    upgrade_head(tmp_db_url)
    with TestClient(create_app(Settings(env="test", db_url=tmp_db_url))) as web:
        yield web


def test_seed_query_and_snapshot_through_http(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "db_connected": True,
        "schema_version": "0008_eval_benchmark_runs",
    }
    reset = client.post(RESET, json=SEED)
    assert reset.status_code == 200
    assert reset.json()["row_counts"]["orders"] == 4

    catalog = client.get(
        "/api/debug/products",
        params={
            "query": "耳机",
            "shop_id": "audio",
            "min_price_cents": 10000,
            "max_price_cents": 10000,
        },
    )
    assert catalog.status_code == 200
    assert [
        (p["product_id"], [(s["sku_id"], s["available_stock"], s["specs"]) for s in p["skus"]])
        for p in catalog.json()
    ] == [("headset", [("black", 0, {"颜色": "黑色"}), ("white", 12, {"颜色": "白色"})])]
    orders = client.get("/api/debug/users/buyer/orders", params={"status": "PAID", "limit": 1})
    assert orders.status_code == 200 and [o["order_id"] for o in orders.json()] == [
        "awaiting-dispatch"
    ]
    assert client.get("/api/debug/users/buyer/orders", params={"status": "CANCELLED"}).json() == []
    delayed = client.get("/api/debug/orders/delayed-parcel").json()
    assert delayed["shipments"][0]["anomaly"] == "delayed"
    older = client.get("/api/debug/orders/older-delivery").json()
    assert older["items"][0]["item_id"] == "older-pouch"
    assert older["after_sales"][0]["refund_cents"] == 300
    snapshot = client.get("/api/debug/snapshot")
    assert (
        snapshot.status_code == 200
        and compute_db_state_hash(snapshot.json()) == reset.json()["db_state_hash"]
    )


@pytest.mark.parametrize("route", ["/api/debug/orders/missing", "/api/debug/users/missing/orders"])
def test_missing_entity_returns_domain_404(client: TestClient, route: str) -> None:
    response = client.get(route)
    assert response.status_code == 404
    assert response.json()["error_code"] == "NOT_FOUND"


@pytest.mark.parametrize(
    "route",
    [
        "/api/debug/products?limit=-1",
        "/api/debug/products?min_price_cents=x",
        "/api/debug/products?min_price_cents=20&max_price_cents=10",
        "/api/debug/users/buyer/orders?status=typo",
    ],
)
def test_bad_query_returns_structured_validation_error(client: TestClient, route: str) -> None:
    response = client.get(route)
    assert response.status_code == 422 and response.json()["error_code"] == "VALIDATION_ERROR"
    assert response.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"seed_file": "other.yaml"},
        {"seed_file": "samples/demo_base.yaml"},
        {"seed_file": "../seeds/policy_pricing_cases.yaml"},
        {"seed_file": "demo_base.yaml", "extra": True},
    ],
)
def test_reset_only_accepts_the_named_fixture(client: TestClient, body: dict[str, object]) -> None:
    response = client.post(RESET, json=body)
    assert response.status_code == 422 and response.json()["error_code"] == "VALIDATION_ERROR"
    assert client.get("/api/debug/products").json() == []


def test_switch_between_bundled_scenarios(client: TestClient) -> None:
    seed = {"seed_file": "policy_pricing_cases.yaml"}
    first = client.post(RESET, json=seed)
    assert first.status_code == 200
    assert client.get("/api/debug/orders/bundle").json()["paid_cents"] == 25600
    assert client.post(RESET, json=SEED).status_code == 200
    assert client.get("/api/debug/orders/bundle").status_code == 404
    assert client.post(RESET, json=seed).json()["db_state_hash"] == first.json()["db_state_hash"]


def test_production_refuses_reset_before_opening_database(tmp_db_url: str) -> None:
    database = make_url(tmp_db_url).database
    assert database is not None
    with TestClient(create_app(Settings(env="prod", db_url=tmp_db_url))) as client:
        response = client.post(RESET, json=SEED)
    assert response.status_code == 403 and response.json()["error_code"] == "FORBIDDEN_ENV"
    assert not Path(database).exists()


def test_unmigrated_health_and_sanitized_sql_error(tmp_db_url: str) -> None:
    database = make_url(tmp_db_url).database
    assert database is not None
    with TestClient(
        create_app(Settings(env="test", db_url=tmp_db_url)), raise_server_exceptions=False
    ) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json() == {
            "status": "unmigrated",
            "db_connected": True,
            "schema_version": None,
        }
        response = client.get("/api/debug/products")
        assert response.status_code == 500
        assert response.json() == {
            "error_code": "INTERNAL_ERROR",
            "message": "Internal server error.",
            "detail": None,
        }
    # Windows rejects unlink while a pooled SQLite connection still owns this file.
    Path(database).unlink()


@pytest.mark.parametrize(
    ("code", "status"),
    [
        (ErrorCode.VERSION_CONFLICT, 409),
        (ErrorCode.VALIDATION_ERROR, 400),
        (ErrorCode.TOOL_NOT_ALLOWED_IN_STATE, 403),
    ],
)
def test_domain_errors_use_shared_http_envelope(
    tmp_db_url: str, code: ErrorCode, status: int
) -> None:
    app = create_app(Settings(env="test", db_url=tmp_db_url))

    def refused() -> None:
        raise ShopPilotDomainError(code, "Rejected.", "Business rule.")

    app.dependency_overrides[get_db_session] = refused
    with TestClient(app) as web:
        response = web.get("/api/debug/products")
    assert response.status_code == status
    assert response.json() == {
        "error_code": code.value,
        "message": "Rejected.",
        "detail": "Business rule.",
    }


@pytest.mark.parametrize(
    ("code", "status"), [(ErrorCode.LLM_UNAVAILABLE, 503), (ErrorCode.GUARDRAIL_BLOCKED, 403)]
)
def test_sensitive_domain_errors_are_sanitized(
    tmp_db_url: str, code: ErrorCode, status: int
) -> None:
    app = create_app(Settings(env="test", db_url=tmp_db_url))

    def unavailable() -> None:
        raise ShopPilotDomainError(code, "private upstream diagnostics", "private rule")

    app.dependency_overrides[get_db_session] = unavailable
    with TestClient(app) as web:
        response = web.get("/api/debug/products")
    assert response.status_code == status and response.json()["error_code"] == code.value
    assert response.json()["detail"] is None
    assert "private upstream diagnostics" not in response.text


def test_openapi_documents_routes_and_actual_error_models(client: TestClient) -> None:
    doc = client.get("/openapi.json").json()
    assert doc["info"]["version"] == "1.0.0"
    paths = doc["paths"]
    assert {path for path, spec in paths.items() if "post" in spec} == {
        RESET,
        "/api/demo/reset",
        "/api/chat/stream",
        "/api/chat",
        "/api/chat/{session_id}/close",
        "/api/desk/{session_id}/claim",
        "/api/desk/{session_id}/reply",
        "/api/desk/{session_id}/decide",
        "/api/events/business",
    }
    assert paths["/health"]["get"]["responses"]["503"]["content"]["application/json"]["schema"][
        "$ref"
    ].endswith("/HealthStatus")
    for path, method, code in [
        (RESET, "post", "403"),
        ("/api/demo/reset", "post", "403"),
        ("/api/chat/stream", "post", "403"),
        ("/api/chat/{session_id}/messages", "get", "404"),
        (RESET, "post", "422"),
        ("/api/chat", "post", "404"),
        ("/api/chat", "post", "422"),
        ("/api/chat", "post", "503"),
        ("/api/debug/orders/{order_id}", "get", "404"),
        ("/api/debug/products", "get", "500"),
    ]:
        schema = paths[path][method]["responses"][code]["content"]["application/json"]["schema"]
        assert schema["$ref"].endswith("/ApiErrorResponse")
    operation = paths["/api/chat"]["post"]
    assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ChatRequest"
    )
    assert operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ChatResponse"
    )
    product_schema = paths["/api/debug/products"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]
    assert product_schema["items"]["$ref"].endswith("/ProductDTO")
    sku_specs_schema = doc["components"]["schemas"]["SkuDTO"]["properties"]["specs"]
    assert sku_specs_schema["type"] == "object"


def test_health_reports_unavailable_when_database_fails(tmp_db_url: str) -> None:
    app = create_app(Settings(env="test", db_url=tmp_db_url))

    class BrokenSession:
        def connection(self) -> None:
            raise OperationalError("SELECT 1", {}, Exception("db down"))

    app.dependency_overrides[get_db_session] = lambda: BrokenSession()
    with TestClient(app) as web:
        response = web.get("/health")
    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "db_connected": False,
        "schema_version": None,
    }
