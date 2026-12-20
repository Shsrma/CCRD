"""Every protected endpoint, every role, one table."""

import pytest

from app.main import app
from conftest import fraud_tx, legit_tx

CONFIG = "/api/v1/organizations/me/config"
KEYS = "/api/v1/organizations/me/api-keys"
USERS = "/api/v1/organizations/me/users"
NEW_USER = {"username": "new-member", "password": "SecurePass123", "role": "analyst"}

EVERYONE = {"superadmin", "admin", "analyst", "viewer", "api_key"}
PEOPLE = EVERYONE - {"api_key"}
OPERATORS = PEOPLE - {"viewer"}
ADMINS = {"superadmin", "admin"}
PLATFORM = {"superadmin"}

# method, path, body, who may call it
MATRIX = [
    ("POST", "/api/v1/transactions/score", legit_tx("tx_matrix_01"), OPERATORS | {"api_key"}),
    ("GET", "/api/v1/transactions", None, EVERYONE),
    ("GET", "/api/v1/transactions/history", None, EVERYONE),
    ("GET", "/api/v1/transactions/tx_fraud_0001", None, EVERYONE),
    ("GET", "/api/v1/analytics/summary", None, EVERYONE),
    ("GET", "/api/v1/alerts", None, PEOPLE),
    ("GET", "/api/v1/alerts/pending/count", None, PEOPLE),
    ("GET", "/api/v1/alerts/1", None, PEOPLE),
    ("PUT", "/api/v1/alerts/1", {"status": "reviewed"}, OPERATORS),
    ("PATCH", "/api/v1/alerts/1/status?new_status=reviewed", None, OPERATORS),
    ("GET", "/api/v1/model/info", None, PEOPLE),
    ("GET", "/api/v1/organizations/me", None, EVERYONE),
    ("GET", CONFIG, None, PEOPLE),
    ("PUT", CONFIG, {"low_threshold": 0.2}, ADMINS),
    ("GET", KEYS, None, ADMINS),
    ("POST", KEYS, {"key_name": "k"}, ADMINS),
    ("DELETE", f"{KEYS}/1", None, ADMINS),
    ("GET", USERS, None, ADMINS),
    ("POST", USERS, NEW_USER, ADMINS),
    ("PATCH", f"{USERS}/3", {"role": "viewer"}, ADMINS),
    ("GET", "/api/v1/settings/", None, PEOPLE),
    ("PATCH", "/api/v1/settings/", {"language": "de"}, PLATFORM),
    ("PATCH", "/api/v1/settings/single", {"type": "language", "value": "de"}, PLATFORM),
    ("POST", "/api/v1/organizations", {"name": "New", "slug": "new-org"}, PLATFORM),
    ("GET", "/api/v1/organizations", None, PLATFORM),
]
PUBLIC = {
    "/health",
    "/api/v1/health",
    "/api/info",
    "/",
    "/api/v1/auth/login",
    "/api/v1/auth/signup",
}


@pytest.fixture
def callers(client, tenant, superadmin):
    client.post("/api/v1/transactions/score", json=fraud_tx(), headers=tenant.analyst)
    key = client.post(KEYS, json={"key_name": "k"}, headers=tenant.admin).json()["raw_key"]
    return {
        "superadmin": {**superadmin, "X-Organization-Id": str(tenant.id)},
        "admin": tenant.admin,
        "analyst": tenant.analyst,
        "viewer": tenant.viewer,
        "api_key": {"X-API-Key": key},
    }


@pytest.mark.parametrize("caller", sorted(EVERYONE))
@pytest.mark.parametrize(
    ("method", "path", "body", "allowed"), MATRIX, ids=[f"{m} {p}" for m, p, _, _ in MATRIX]
)
def test_role_matrix(client, callers, caller, method, path, body, allowed):
    response = client.request(method, path, json=body, headers=callers[caller])
    if caller in allowed:
        assert response.is_success, response.text
    else:
        assert response.status_code in (401, 403), response.text


@pytest.mark.parametrize(("method", "path"), [(m, p) for m, p, _, _ in MATRIX])
def test_anonymous_callers_are_rejected(client, tenant, method, path):
    assert client.request(method, path).status_code == 401


def test_every_route_rejects_anonymous_callers(client, tenant):
    """Covers routes that someone adds later and forgets to protect."""
    checked = 0
    for path, operations in app.openapi()["paths"].items():
        if path in PUBLIC:
            continue
        url = path.replace("{", "").replace("}", "")
        for method in operations:
            assert client.request(method.upper(), url).status_code == 401, (method, path)
            checked += 1
    assert checked >= len(MATRIX)


def test_revoked_and_invalid_api_keys(client, tenant):
    created = client.post(KEYS, json={"key_name": "k"}, headers=tenant.admin).json()
    key = {"X-API-Key": created["raw_key"]}
    assert client.get("/api/v1/transactions", headers=key).status_code == 200
    listed = client.get(KEYS, headers=tenant.admin)
    assert created["raw_key"] not in listed.text
    assert listed.json()[0]["last_used_at"] is not None

    assert client.delete(f"{KEYS}/{created['id']}", headers=tenant.admin).status_code == 204
    assert client.get("/api/v1/transactions", headers=key).status_code == 401
    # An invalid key is refused even next to a valid session.
    assert client.get("/api/v1/transactions", headers={**tenant.admin, **key}).status_code == 401


def test_member_management(client, tenant):
    for role in ("superadmin", "fraud_officer"):
        body = {**NEW_USER, "role": role}
        assert client.post(USERS, json=body, headers=tenant.admin).status_code == 422

    users = {u["username"]: u["id"] for u in client.get(USERS, headers=tenant.admin).json()}
    own = client.patch(
        f"{USERS}/{users['alpha-tenant_admin']}", json={"role": "viewer"}, headers=tenant.admin
    )
    assert own.status_code == 400

    analyst = f"{USERS}/{users['alpha-analyst']}"
    assert client.patch(analyst, json={"is_active": False}, headers=tenant.admin).is_success
    assert client.get("/api/v1/alerts", headers=tenant.analyst).status_code == 401
