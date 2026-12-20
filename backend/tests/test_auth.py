"""Signup, login, tokens, rate limiting and two-factor login."""

import time
from datetime import timedelta

import jwt
import pytest

from app.core import security
from app.core.config import get_settings
from app.core.security import create_access_token, totp_code
from app.models import Organization, User
from conftest import PASSWORD, login

SIGNUP = "/api/v1/auth/signup"
LOGIN = "/api/v1/auth/login"
ME = "/api/v1/auth/me"


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestSignup:
    def test_creates_an_isolated_organization(self, client, test_db, tenant):
        response = client.post(
            SIGNUP,
            json={
                "username": "newuser",
                "email": "new@example.com",
                "password": "SecurePass123",
                "organization_name": "Alpha",  # same name as an existing tenant
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["role"] == "tenant_admin"
        assert data["organization_id"] != tenant.id
        assert "password" not in response.text
        assert "otp_secret" not in response.text
        assert test_db.query(Organization).count() == 2

    def test_cannot_choose_role_or_organization(self, client, tenant):
        response = client.post(
            SIGNUP,
            json={
                "username": "sneaky",
                "password": "SecurePass123",
                "role": "superadmin",
                "organization_id": tenant.id,
            },
        )
        assert response.json()["role"] == "tenant_admin"
        assert response.json()["organization_id"] != tenant.id

    def test_duplicate_username(self, client, tenant):
        body = {"username": "alpha-analyst", "password": "SecurePass123"}
        response = client.post(SIGNUP, json=body)
        assert response.status_code == 400
        assert "already exists" in response.json()["detail"]

    @pytest.mark.parametrize(
        "changes",
        [
            {"password": "weakpass"},
            {"password": "Aa1" + "x" * 80},
            {"password": "Aa1" + "é" * 40},  # 43 characters but 83 bytes
            {"username": "ab"},
            {"email": "not-an-email"},
        ],
    )
    def test_invalid_input(self, client, changes):
        body = {"username": "someone", "password": "SecurePass123", **changes}
        assert client.post(SIGNUP, json=body).status_code == 422

    def test_validation_error_does_not_echo_the_password(self, client):
        response = client.post(SIGNUP, json={"username": "ab", "password": "hunter2-weak"})
        assert response.status_code == 422
        assert "hunter2-weak" not in response.text

    def test_rate_limited(self, client):
        for i in range(get_settings().signup_rate_limit_attempts):
            client.post(SIGNUP, json={"username": f"user{i}", "password": "SecurePass123"})
        response = client.post(SIGNUP, json={"username": "onemore", "password": "SecurePass123"})
        assert response.status_code == 429


class TestLogin:
    def test_success(self, client, tenant):
        response = client.post(LOGIN, json={"username": "alpha-analyst", "password": PASSWORD})
        data = response.json()
        assert response.status_code == 200
        assert data["token_type"] == "bearer"
        assert data["expires_in"] > 0

    def test_wrong_password_and_unknown_user_look_the_same(self, client, tenant):
        wrong = client.post(LOGIN, json={"username": "alpha-analyst", "password": "Wrong1234"})
        unknown = client.post(LOGIN, json={"username": "nobody", "password": "Wrong1234"})
        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json() == unknown.json()
        assert "Incorrect" in wrong.json()["detail"]

    def test_disabled_user(self, client, test_db, tenant):
        test_db.query(User).filter_by(username="alpha-viewer").update({"is_active": False})
        test_db.commit()
        response = client.post(LOGIN, json={"username": "alpha-viewer", "password": PASSWORD})
        assert response.status_code == 403
        assert client.get(ME, headers=tenant.viewer).status_code == 401

    def test_rate_limited_after_repeated_failures(self, client, tenant):
        bad = {"username": "alpha-analyst", "password": "Wrong1234"}
        for _ in range(get_settings().login_rate_limit_attempts):
            assert client.post(LOGIN, json=bad).status_code == 401
        blocked = client.post(LOGIN, json={**bad, "password": PASSWORD})
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) > 0
        assert login(client, "alpha-viewer")  # other accounts still work


class TestTokens:
    def test_missing(self, client, tenant):
        response = client.get("/api/v1/alerts/")
        assert response.status_code == 401
        assert response.json()["code"] == "not_authenticated"
        assert response.headers["WWW-Authenticate"] == "Bearer"

    @pytest.mark.parametrize("value", ["Bearer not.a.token", "Bearer ", "Basic abc", "junk"])
    def test_malformed(self, client, tenant, value):
        assert client.get(ME, headers={"Authorization": value}).status_code == 401

    def _token(self, key=None, algorithm="HS256", **claims):
        payload = {"sub": "alpha-analyst", "tv": 0, "exp": time.time() + 60, **claims}
        payload = {k: v for k, v in payload.items() if v is not None}
        return jwt.encode(payload, key or get_settings().secret_key, algorithm=algorithm)

    def test_expired(self, client, tenant):
        token = create_access_token(
            {"sub": "alpha-analyst", "tv": 0},
            get_settings().secret_key,
            expires_delta=timedelta(seconds=-5),
        )
        response = client.get(ME, headers=bearer(token))
        assert response.status_code == 401
        assert response.json()["code"] == "token_expired"

    def test_forged_tokens_are_rejected(self, client, tenant):
        good = {"sub": "alpha-analyst"}
        assert client.get(ME, headers=bearer(self._token(**good))).status_code == 200
        forged = [
            self._token(key="x" * 64, **good),
            self._token(exp=None, **good),
            self._token(tv=None, **good),
            self._token(tv=7, **good),
            self._token(sub="nobody"),
            jwt.encode({**good, "tv": 0, "exp": time.time() + 60}, None, algorithm="none"),
        ]
        for token in forged:
            assert client.get(ME, headers=bearer(token)).status_code == 401

    def test_logout_revokes_existing_tokens(self, client, tenant):
        second = login(client, "alpha-analyst")
        assert client.post("/api/v1/auth/logout", headers=tenant.analyst).status_code == 200
        for headers in (tenant.analyst, second):
            response = client.get(ME, headers=headers)
            assert response.status_code == 401
            assert response.json()["code"] == "token_revoked"
        assert client.get(ME, headers=login(client, "alpha-analyst")).status_code == 200

    def test_profile(self, client, tenant):
        data = client.get(ME, headers=tenant.viewer).json()
        assert data["user"]["role"] == "viewer"
        assert data["organization"]["id"] == tenant.id
        assert "transaction:score" not in data["permissions"]


class TestTwoFactor:
    def test_rfc6238_vector(self):
        # RFC 6238 appendix B, SHA-1, T=59s, last six digits.
        assert totp_code("GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ", 59 // 30) == "287082"

    def test_full_flow(self, client, test_db, tenant, monkeypatch):
        clock = [1_800_000_000.0]
        monkeypatch.setattr(security.time, "time", lambda: clock[0])

        def code():
            return totp_code(secret, int(clock[0]) // 30)

        headers = tenant.analyst
        secret = client.post("/api/v1/auth/mfa/setup", headers=headers).json()["secret"]
        user = test_db.query(User).filter_by(username="alpha-analyst").one()
        assert secret not in user.otp_secret  # encrypted at rest

        credentials = {"username": "alpha-analyst", "password": PASSWORD}
        assert client.post(LOGIN, json=credentials).status_code == 200  # not enabled yet
        body = {"otp_code": code()}
        assert client.post("/api/v1/auth/mfa/enable", json=body, headers=headers).is_success

        asked = client.post(LOGIN, json=credentials)
        assert (asked.status_code, asked.json()["code"]) == (401, "mfa_required")
        replayed = client.post(LOGIN, json={**credentials, **body})
        assert (replayed.status_code, replayed.json()["code"]) == (401, "mfa_invalid")

        clock[0] += 30
        assert client.post(LOGIN, json={**credentials, "otp_code": code()}).status_code == 200

        wrong_password = {**credentials, "password": "Wrong1234"}
        assert client.post(LOGIN, json=wrong_password).json()["code"] == "invalid_credentials"

    def test_secrets_are_random(self):
        assert len({security.generate_totp_secret() for _ in range(50)}) == 50

    def test_sensitive_values_are_never_logged(self, client, tenant, caplog, monkeypatch):
        """Regression test for historical clear-text OTP logging in auth.py."""
        import logging

        clock = [1_800_000_000.0]
        monkeypatch.setattr(security.time, "time", lambda: clock[0])
        signup_password = "UniqueSignupSecret99"

        with caplog.at_level(logging.DEBUG, logger="app"):
            signup = client.post(
                SIGNUP,
                json={
                    "username": "log-check-user",
                    "email": "logcheck@example.com",
                    "password": signup_password,
                    "organization_name": "Log Check Org",
                },
            )
            assert signup.status_code == 201

            wrong_password = "UniqueWrongPassword88"
            client.post(LOGIN, json={"username": "log-check-user", "password": wrong_password})

            login_resp = client.post(
                LOGIN, json={"username": "log-check-user", "password": signup_password}
            )
            assert login_resp.status_code == 200
            token = login_resp.json()["access_token"]
            headers = bearer(token)

            setup = client.post("/api/v1/auth/mfa/setup", headers=headers)
            assert setup.status_code == 200
            secret = setup.json()["secret"]
            enable_code = totp_code(secret, int(clock[0]) // 30)
            assert client.post(
                "/api/v1/auth/mfa/enable", json={"otp_code": enable_code}, headers=headers
            ).is_success

            clock[0] += 30
            mfa_code = totp_code(secret, int(clock[0]) // 30)
            mfa_login = client.post(
                LOGIN,
                json={
                    "username": "log-check-user",
                    "password": signup_password,
                    "otp_code": mfa_code,
                },
            )
            assert mfa_login.status_code == 200
            mfa_token = mfa_login.json()["access_token"]

            clock[0] += 30
            disable_code = totp_code(secret, int(clock[0]) // 30)
            assert client.post(
                "/api/v1/auth/mfa/disable",
                json={"otp_code": disable_code},
                headers=bearer(mfa_token),
            ).is_success

        combined_logs = "\n".join(record.getMessage() for record in caplog.records)
        for sensitive in (
            signup_password,
            wrong_password,
            secret,
            enable_code,
            mfa_code,
            disable_code,
            token,
            mfa_token,
            "log-check-user",
        ):
            assert sensitive not in combined_logs
