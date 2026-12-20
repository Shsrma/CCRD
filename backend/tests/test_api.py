"""Scoring, history, alerts, configuration, settings and error format over HTTP."""

import json

import pytest

from app.core.webhooks import validate_webhook_url
from app.fraud_engine import FraudDecisionEngine
from app.main import app
from app.models import Alert, FraudPrediction, TenantConfig, Transaction
from app.services import scoring
from conftest import fraud_tx, legit_tx

SCORE = "/api/v1/transactions/score"
CONFIG = "/api/v1/organizations/me/config"


class TestScoring:
    def test_legitimate(self, client, test_db, tenant, operational_model):
        response = client.post(SCORE, json=legit_tx(), headers=tenant.analyst)
        data = response.json()
        assert response.status_code == 200
        assert data["recommended_action"] == "APPROVE"
        assert data["scoring_mode"] == "hybrid"
        assert data["model_version"] == operational_model.version

        tx = test_db.query(Transaction).one()
        prediction = test_db.query(FraudPrediction).one()
        assert tx.organization_id == prediction.organization_id == tenant.id
        assert tx.created_by is not None
        assert tx.risk_score == prediction.risk_score == data["risk_score"]
        assert test_db.query(Alert).count() == 0

    def test_fraud_creates_one_alert(self, client, test_db, tenant):
        response = client.post(SCORE, json=fraud_tx(), headers=tenant.analyst)
        assert response.json()["recommended_action"] == "DECLINE"
        alert = test_db.query(Alert).one()
        assert (alert.severity, alert.alert_status) == ("HIGH", "pending")
        assert alert.threshold == 0.7

    def test_repeated_request_returns_the_same_decision(self, client, test_db, tenant):
        first = client.post(SCORE, json=fraud_tx(), headers=tenant.analyst)
        second = client.post(SCORE, json=fraud_tx(), headers=tenant.analyst)
        assert first.status_code == 200
        assert first.json() == second.json()
        assert test_db.query(Transaction).count() == 1
        assert test_db.query(FraudPrediction).count() == 1
        assert test_db.query(Alert).count() == 1

    def test_reference_reused_for_other_data(self, client, tenant):
        client.post(SCORE, json=legit_tx(amount=10), headers=tenant.analyst)
        response = client.post(SCORE, json=legit_tx(amount=9000), headers=tenant.analyst)
        assert response.status_code == 409
        assert response.json()["code"] == "reference_conflict"

    def test_concurrent_duplicate_is_replayed(self, client, test_db, tenant, monkeypatch):
        first = client.post(SCORE, json=legit_tx(), headers=tenant.analyst).json()
        real, calls = scoring._find_existing, []

        def misses_once(*args):
            calls.append(args)
            return None if len(calls) == 1 else real(*args)

        monkeypatch.setattr(scoring, "_find_existing", misses_once)
        response = client.post(SCORE, json=legit_tx(), headers=tenant.analyst)
        assert response.json() == first
        assert len(calls) == 2
        assert test_db.query(Transaction).count() == 1

    def test_failed_write_stores_nothing(self, client, test_db, tenant, monkeypatch):
        def broken_alert(**_):
            raise RuntimeError("secret internal detail")

        monkeypatch.setattr(scoring, "Alert", broken_alert)
        response = client.post(SCORE, json=fraud_tx(), headers=tenant.analyst)
        assert response.status_code == 500
        assert response.json()["code"] == "internal_error"
        assert "secret" not in response.text
        assert test_db.query(Transaction).count() == 0

    @pytest.mark.parametrize(
        "changes",
        [
            {"amount": -50},
            {"amount": 2_000_000},
            {"currency": "XXX"},
            {"merchant_category": "dining"},
            {"transaction_hour": 24},
            {"country": "U1"},
            {"device_trust_score": 1.5},
            {"transaction_reference": "      "},
        ],
    )
    def test_invalid_input(self, client, tenant, changes):
        body = {**legit_tx(), **changes}
        response = client.post(SCORE, json=body, headers=tenant.analyst)
        assert response.status_code == 422
        data = response.json()
        assert data["code"] == "validation_error"
        assert data["errors"]

    def test_amount_limit_is_in_usd(self, client, tenant):
        body = legit_tx(amount=1_500_000, average_transaction_amount=1e6, currency="JPY")
        assert client.post(SCORE, json=body, headers=tenant.analyst).status_code == 200

    def test_without_a_model_nothing_claims_to_be_one(self, client, tenant, tmp_path, monkeypatch):
        offline = FraudDecisionEngine(str(tmp_path / "none.joblib"), str(tmp_path / "none.json"))
        # Not setattr(): State keeps its values in a private dict, which setattr() cannot restore.
        monkeypatch.setitem(app.state._state, "fraud_engine", offline)

        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["product_model_operational"] is False
        assert client.get("/api/info").json()["ml_model_loaded"] is False

        info = client.get("/api/v1/model/info", headers=tenant.viewer).json()
        assert info["is_operational"] is False
        assert info["evaluation_metrics"] is None
        assert "train" in info["unavailable_reason"]

        decision = client.post(SCORE, json=fraud_tx(), headers=tenant.analyst).json()
        assert decision["scoring_mode"] == "rules_only"
        assert decision["model_version"] == "rules-only"
        assert "ML_UNAVAILABLE_RULES_ONLY" in decision["reason_codes"]
        assert decision["recommended_action"] == "DECLINE"


class TestHistory:
    @pytest.fixture
    def scored(self, client, tenant):
        for i in range(3):
            client.post(SCORE, json=legit_tx(f"tx_legit_{i}"), headers=tenant.analyst)
        client.post(SCORE, json=fraud_tx(), headers=tenant.analyst)
        return tenant

    def test_empty(self, client, tenant):
        data = client.get("/api/v1/transactions/history", headers=tenant.viewer).json()
        assert data["total"] == 0
        assert data["transactions"] == []

    def test_pagination_and_filters(self, client, scored):
        page = client.get("/api/v1/transactions?limit=2", headers=scored.viewer).json()
        assert page["total"] == 4
        assert [t["transaction_reference"] for t in page["transactions"]] == [
            "tx_fraud_0001",
            "tx_legit_2",
        ]
        declined = client.get("/api/v1/transactions?action=decline", headers=scored.viewer).json()
        assert declined["total"] == 1
        for query in ("action=nope", "risk_level=nope"):
            response = client.get(f"/api/v1/transactions?{query}", headers=scored.viewer)
            assert response.status_code == 400
        for query in ("skip=-1", "limit=0", "limit=99999"):
            response = client.get(f"/api/v1/transactions?{query}", headers=scored.viewer)
            assert response.status_code == 422

    def test_lookup(self, client, scored):
        by_ref = client.get("/api/v1/transactions/tx_legit_1", headers=scored.viewer).json()
        by_id = client.get(f"/api/v1/transactions/{by_ref['id']}", headers=scored.viewer).json()
        assert by_id == by_ref
        assert by_ref["amount"] == 42.5
        for missing in ("tx_missing", "999", "9" * 40, "²"):
            response = client.get(f"/api/v1/transactions/{missing}", headers=scored.viewer)
            assert response.status_code == 404

    def test_summary_counts_everything(self, client, scored):
        data = client.get("/api/v1/analytics/summary", headers=scored.viewer).json()
        assert data["total"] == 4
        assert data["actions"] == {"approve": 3, "review": 0, "decline": 1}
        assert sum(b["count"] for b in data["score_buckets"]) == 4
        assert data["open_alerts"] == data["alerts_by_status"]["pending"] == 1

    def test_retired_predict_endpoint(self, client, tenant):
        url = "/api/v1/transactions/predict"
        body = {"amount": 50.0, "timestamp": 1704067200.0, "features": [0.1, -0.5]}
        response = client.post(url, json=body, headers=tenant.analyst)
        assert response.status_code == 410
        assert "/score" in response.json()["detail"]


class TestAlerts:
    def test_workflow(self, client, tenant):
        client.post(SCORE, json=fraud_tx(), headers=tenant.analyst)
        alert_id = client.get("/api/v1/alerts/", headers=tenant.analyst).json()[0]["id"]
        url = f"/api/v1/alerts/{alert_id}"
        for status in ("investigating", "reviewed", "resolved", "false_positive"):
            response = client.put(url, json={"status": status}, headers=tenant.analyst)
            assert response.json()["alert_status"] == status
        for bad in ({"status": "ARBITRARY"}, {"status": ""}, {}):
            assert client.put(url, json=bad, headers=tenant.analyst).status_code == 422
        bad_patch = client.patch(f"{url}/status?new_status=ARBITRARY", headers=tenant.analyst)
        assert bad_patch.status_code == 400
        assert client.get(url, headers=tenant.analyst).json()["alert_status"] == "false_positive"

    def test_filter(self, client, tenant):
        client.post(SCORE, json=fraud_tx(), headers=tenant.analyst)
        for status, expected in (("pending", 1), ("resolved", 0)):
            url = f"/api/v1/alerts/?alert_status={status}"
            assert len(client.get(url, headers=tenant.viewer).json()) == expected
        url = "/api/v1/alerts/?alert_status=invalid_status"
        assert client.get(url, headers=tenant.viewer).status_code == 400


class TestTenantConfig:
    @pytest.mark.parametrize(
        "body",
        [
            {"rules_config": "{NOT_VALID_JSON"},
            {"rules_config": "[]"},
            {"rules_config": "[" * 3000},
            {"rules_config": {"unknown_rule": {}}},
            {"rules_config": {"high_amount": {"typo": 1}}},
            {"rules_config": {"high_amount": {"absolute_threshold": -1}}},
            {"low_threshold": 0.8, "high_threshold": 0.4},
            {"low_threshold": 0.7},  # equal to the stored high threshold
            {"high_threshold": 1.5},
            {"webhook_url": "http://example.com/hook"},
            {"webhook_url": "https://169.254.169.254/latest"},
        ],
    )
    def test_invalid_config_is_rejected_and_harmless(self, client, tenant, body):
        before = client.get(CONFIG, headers=tenant.admin).json()
        response = client.put(CONFIG, json=body, headers=tenant.admin)
        assert response.status_code == 422, response.text
        assert client.get(CONFIG, headers=tenant.admin).json() == before
        assert client.post(SCORE, json=legit_tx(), headers=tenant.analyst).status_code == 200

    def test_corrupt_stored_config_does_not_lock_the_tenant_out(self, client, test_db, tenant):
        test_db.query(TenantConfig).update({"rules_config": "{broken"})
        test_db.commit()
        assert client.post(SCORE, json=legit_tx(), headers=tenant.analyst).status_code == 200
        repaired = client.put(CONFIG, json={"rules_config": {}}, headers=tenant.admin)
        assert repaired.json()["rules_config"] == "{}"

    def test_rules_config_changes_scoring(self, client, tenant):
        tx = {"amount": 900, "average_transaction_amount": 800}
        before = client.post(SCORE, json=legit_tx("tx_before_1", **tx), headers=tenant.analyst)
        assert before.json()["triggered_rules"] == []
        rules = {"high_amount": {"absolute_threshold": 500}}
        for encoded in (rules, json.dumps(rules)):
            body = {"rules_config": encoded}
            assert client.put(CONFIG, json=body, headers=tenant.admin).is_success
        after = client.post(SCORE, json=legit_tx("tx_after_1", **tx), headers=tenant.analyst)
        assert after.json()["triggered_rules"] == ["HIGH_AMOUNT_ANOMALY"]

    def test_thresholds_change_the_decision(self, client, tenant):
        tx = {"amount": 6000, "average_transaction_amount": 5500}  # one HIGH rule on its own
        first = client.post(SCORE, json=legit_tx("tx_first_1", **tx), headers=tenant.analyst)
        assert first.json()["recommended_action"] == "REVIEW"
        body = {"low_threshold": 0.1, "high_threshold": 0.3}
        assert client.put(CONFIG, json=body, headers=tenant.admin).is_success
        second = client.post(SCORE, json=legit_tx("tx_second_1", **tx), headers=tenant.analyst)
        assert second.json()["recommended_action"] == "DECLINE"

    def test_webhook_can_be_set_and_cleared(self, client, tenant):
        for value in ("https://hooks.example.com/ccrd", None):
            response = client.put(CONFIG, json={"webhook_url": value}, headers=tenant.admin)
            assert response.json()["webhook_url"] == value

    @pytest.mark.parametrize(
        "url",
        [
            "https://localhost/x",
            "https://127.0.0.1/x",
            "https://127.1/x",
            "https://2130706433/x",
            "https://0x7f000001/x",
            "https://10.0.0.5/x",
            "https://[::1]/x",
            "https://[::ffff:127.0.0.1]/x",
            "https://db.internal/x",
            "https://user:pw@example.com/x",
            "https://example.com:22/x",
            "https://exa mple.com/x",
            "ftp://example.com/x",
            "https:///x",
        ],
    )
    def test_unsafe_webhooks(self, url):
        with pytest.raises(ValueError):
            validate_webhook_url(url)


class TestPlatformSettings:
    URL = "/api/v1/settings/"

    def test_saved_and_used_for_new_organizations(self, client, superadmin):
        body = {"type": "fraud_threshold", "value": 0.6}
        updated = client.patch(f"{self.URL}single", json=body, headers=superadmin)
        assert updated.status_code == 200, updated.text
        assert client.get(self.URL, headers=superadmin).json()["fraud_threshold"] == 0.6

        org = client.post(
            "/api/v1/organizations", json={"name": "New", "slug": "new-org"}, headers=superadmin
        ).json()
        headers = {**superadmin, "X-Organization-Id": str(org["id"])}
        assert client.get(CONFIG, headers=headers).json()["high_threshold"] == 0.6

    def test_partial_update(self, client, superadmin):
        data = client.patch(self.URL, json={"language": "de"}, headers=superadmin).json()
        assert data["language"] == "de"
        assert data["fraud_threshold"] == 0.7

    @pytest.mark.parametrize(
        "body",
        [
            {"type": "fraud_threshold", "value": 1.5},
            {"type": "fraud_threshold", "value": "abc"},
            {"type": "unknown", "value": 1},
        ],
    )
    def test_invalid(self, client, superadmin, body):
        response = client.patch(f"{self.URL}single", json=body, headers=superadmin)
        assert response.status_code == 422


class TestPlatform:
    def test_duplicate_slug(self, client, tenant, superadmin):
        body = {"name": "Clone", "slug": "alpha"}
        response = client.post("/api/v1/organizations", json=body, headers=superadmin)
        assert response.status_code in (400, 409)

    def test_health_and_root(self, client, operational_model):
        assert client.get("/health").json()["status"] == "healthy"
        assert client.get("/api/v1/health").status_code == 200

    def test_model_info(self, client, tenant, operational_model):
        info = client.get("/api/v1/model/info", headers=tenant.viewer).json()
        assert info["is_operational"] is True
        assert info["evaluation_metrics"] == operational_model.metadata["evaluation_metrics"]
        assert len(info["registered_rules"]) == 6

    def test_error_format(self, client, tenant):
        responses = [
            client.get("/api/v1/nope"),
            client.delete("/health"),
            client.get("/api/v1/alerts"),
            client.get("/api/v1/alerts/999", headers=tenant.viewer),
            client.get("/api/v1/alerts/abc", headers=tenant.viewer),
        ]
        assert [r.status_code for r in responses] == [404, 405, 401, 404, 422]
        for response in responses:
            assert isinstance(response.json()["detail"], str)
            assert isinstance(response.json()["code"], str)

    def test_security_headers(self, client):
        headers = client.get("/api/v1/health").headers
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["X-Frame-Options"] == "DENY"
        assert "Content-Security-Policy" in headers

    @pytest.mark.parametrize(
        ("origin", "allowed"),
        [("http://localhost:5173", True), ("https://evil.example.com", False)],
    )
    def test_cors(self, client, origin, allowed):
        response = client.options(
            SCORE,
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        assert (response.headers.get("access-control-allow-origin") == origin) is allowed
