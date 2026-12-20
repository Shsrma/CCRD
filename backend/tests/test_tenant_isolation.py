"""No tenant can read, change or infer anything about another tenant."""

import pytest
from conftest import fraud_tx, legit_tx

from app.models import Alert, Organization, Transaction

SCORE = "/api/v1/transactions/score"
REFERENCE = "tx_fraud_0001"


@pytest.fixture
def alpha_alert(client, tenant, test_db):
    assert client.post(SCORE, json=fraud_tx(REFERENCE), headers=tenant.analyst).is_success
    return test_db.query(Alert).one()


def new_key(client, admin, name="key") -> tuple[int, dict]:
    body = client.post(
        "/api/v1/organizations/me/api-keys", json={"key_name": name}, headers=admin
    ).json()
    return body["id"], {"X-API-Key": body["raw_key"]}


class TestAlerts:
    def test_cannot_read(self, client, alpha_alert, other_tenant):
        for path in (f"/api/v1/alerts/{alpha_alert.id}", "/api/v1/alerts/999999"):
            response = client.get(path, headers=other_tenant.admin)
            assert response.status_code == 404
            assert response.json() == {"detail": "Alert not found", "code": "not_found"}
        assert client.get("/api/v1/alerts", headers=other_tenant.admin).json() == []

    def test_cannot_modify(self, client, test_db, alpha_alert, other_tenant):
        url = f"/api/v1/alerts/{alpha_alert.id}"
        body = {"status": "resolved"}
        assert client.put(url, json=body, headers=other_tenant.admin).status_code == 404
        patched = client.patch(f"{url}/status?new_status=resolved", headers=other_tenant.admin)
        assert patched.status_code == 404
        test_db.expire_all()
        assert test_db.query(Alert).one().alert_status == "pending"

    def test_counts_are_scoped(self, client, alpha_alert, tenant, other_tenant):
        url = "/api/v1/alerts/pending/count"
        assert client.get(url, headers=tenant.viewer).json() == {"pending_count": 1}
        assert client.get(url, headers=other_tenant.viewer).json() == {"pending_count": 0}


class TestTransactions:
    def test_cannot_read(self, client, test_db, alpha_alert, other_tenant):
        tx_id = test_db.query(Transaction).one().id
        for key in (REFERENCE, tx_id):
            url = f"/api/v1/transactions/{key}"
            assert client.get(url, headers=other_tenant.admin).status_code == 404
        for url in ("/api/v1/transactions", "/api/v1/transactions/history"):
            assert client.get(url, headers=other_tenant.admin).json()["total"] == 0
        summary = client.get("/api/v1/analytics/summary", headers=other_tenant.admin).json()
        assert summary["total"] == 0
        assert summary["open_alerts"] == 0

    def test_same_reference_is_scored_independently(
        self, client, test_db, alpha_alert, other_tenant
    ):
        response = client.post(SCORE, json=legit_tx(REFERENCE), headers=other_tenant.analyst)
        assert response.status_code == 200
        assert response.json()["recommended_action"] == "APPROVE"
        assert test_db.query(Transaction).filter_by(transaction_reference=REFERENCE).count() == 2


class TestOrganizations:
    def test_header_cannot_switch_tenant(self, client, alpha_alert, tenant, other_tenant):
        headers = {**other_tenant.admin, "X-Organization-Id": str(tenant.id)}
        assert client.get("/api/v1/alerts", headers=headers).status_code == 403

    def test_header_is_ignored_for_api_keys(self, client, alpha_alert, tenant, other_tenant):
        _, key = new_key(client, other_tenant.admin)
        headers = {**key, "X-Organization-Id": str(tenant.id)}
        assert client.get("/api/v1/transactions", headers=headers).json()["total"] == 0

    def test_cannot_revoke_foreign_key(self, client, tenant, other_tenant):
        key_id, key = new_key(client, tenant.admin)
        url = f"/api/v1/organizations/me/api-keys/{key_id}"
        assert client.delete(url, headers=other_tenant.admin).status_code == 404
        assert client.get("/api/v1/transactions", headers=key).status_code == 200

    def test_cannot_manage_foreign_members(self, client, tenant, other_tenant):
        members = client.get("/api/v1/organizations/me/users", headers=tenant.admin).json()
        url = f"/api/v1/organizations/me/users/{members[1]['id']}"
        response = client.patch(url, json={"role": "viewer"}, headers=other_tenant.admin)
        assert response.status_code == 404

    def test_disabled_organization_is_locked_out(self, client, test_db, tenant):
        _, key = new_key(client, tenant.admin)
        test_db.query(Organization).filter_by(id=tenant.id).update({"is_active": False})
        test_db.commit()
        assert client.get("/api/v1/alerts", headers=tenant.admin).status_code == 403
        assert client.get("/api/v1/transactions", headers=key).status_code == 401

    def test_superadmin_must_select_a_tenant(self, client, alpha_alert, tenant, superadmin):
        response = client.get("/api/v1/alerts", headers=superadmin)
        assert response.json()["code"] == "organization_required"
        headers = {**superadmin, "X-Organization-Id": str(tenant.id)}
        assert len(client.get("/api/v1/alerts", headers=headers).json()) == 1
        headers["X-Organization-Id"] = "999"
        assert client.get("/api/v1/alerts", headers=headers).status_code == 404
