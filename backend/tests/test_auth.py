from __future__ import annotations

import base64
import io
import json
import os
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import auth
from backend.app.auth import (
    DEV_DEFAULT_PASSWORD,
    DEV_DEFAULT_USERNAME,
    AuthConfigurationError,
    InvalidTokenError,
    create_token,
    load_auth_config,
    verify_token,
)
from backend.app.main import create_app, get_prediction_function
from backend.tests.test_predict import EXPECTED_RESULT, wav_bytes

TEST_SECRET = "unit-test-secret-that-is-long-enough-123"
ENV_KEYS = ("SER_ENVIRONMENT", "DEMO_USERNAME", "DEMO_PASSWORD", "AUTH_SECRET")


def _clean_env(**overrides: str) -> dict[str, str]:
    """Environment with auth variables removed, then the given overrides applied."""
    env = {key: value for key, value in os.environ.items() if key not in ENV_KEYS}
    env.update(overrides)
    return env


class AuthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = patch.dict(os.environ, _clean_env(DEMO_USERNAME="demo", DEMO_PASSWORD="demo123", AUTH_SECRET=TEST_SECRET), clear=True)
        self.env.start()
        self.application = create_app()
        self.application.dependency_overrides[get_prediction_function] = lambda: (lambda path: dict(EXPECTED_RESULT))
        self.client = TestClient(self.application)

    def tearDown(self) -> None:
        self.client.close()
        self.env.stop()

    def login(self, username: str = "demo", password: str = "demo123"):
        return self.client.post("/api/v1/login", json={"username": username, "password": password})

    def predict(self, headers: dict[str, str] | None = None):
        return self.client.post("/api/v1/predict", files={"file": ("voice.wav", wav_bytes(), "audio/wav")}, headers=headers or {})

    def bearer(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_login_success_returns_a_verifiable_eight_hour_token(self) -> None:
        response = self.login()
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["username"], "demo")
        self.assertEqual(body["token_type"], "bearer")
        self.assertEqual(verify_token(body["token"], TEST_SECRET), "demo")
        self.assertAlmostEqual(body["expires_at"] - time.time(), 8 * 60 * 60, delta=30)

    def test_wrong_password_or_username_is_rejected_with_the_same_message(self) -> None:
        wrong_password = self.login(password="nope")
        wrong_username = self.login(username="someone")
        for response in (wrong_password, wrong_username):
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json()["detail"], "Invalid username or password.")
            self.assertEqual(response.headers["www-authenticate"], "Bearer")

    def test_predict_without_a_token_returns_401(self) -> None:
        response = self.predict()
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.headers["www-authenticate"], "Bearer")

    def test_malformed_authorization_headers_return_401(self) -> None:
        for header in ("Basic abc", "Bearer", "Bearer    ", "token-without-scheme"):
            with self.subTest(header=header):
                self.assertEqual(self.predict({"Authorization": header}).status_code, 401)

    def test_expired_token_returns_401(self) -> None:
        token, _ = create_token("demo", TEST_SECRET, now=int(time.time()) - 2 * auth.TOKEN_TTL_SECONDS)
        self.assertEqual(self.predict(self.bearer(token)).status_code, 401)

    def test_tampered_payload_returns_401(self) -> None:
        token, _ = create_token("demo", TEST_SECRET)
        body, signature = token.split(".")
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        claims["sub"] = "admin"
        forged_body = base64.urlsafe_b64encode(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode()).rstrip(b"=").decode()
        self.assertEqual(self.predict(self.bearer(f"{forged_body}.{signature}")).status_code, 401)

    def test_token_signed_with_another_secret_returns_401(self) -> None:
        token, _ = create_token("demo", "a-different-secret-value-that-is-long")
        self.assertEqual(self.predict(self.bearer(token)).status_code, 401)

    def test_garbage_tokens_return_401(self) -> None:
        for token in ("", "abc", "a.b.c", "....", "%%%.%%%"):
            with self.subTest(token=token):
                self.assertEqual(self.predict(self.bearer(token)).status_code, 401)

    def test_predict_with_a_valid_token_succeeds(self) -> None:
        token = self.login().json()["token"]
        response = self.predict(self.bearer(token))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), EXPECTED_RESULT)

    def test_health_remains_public(self) -> None:
        self.assertEqual(self.client.get("/api/v1/health").status_code, 200)

    def test_logout_requires_a_valid_token(self) -> None:
        self.assertEqual(self.client.post("/api/v1/logout").status_code, 401)
        token = self.login().json()["token"]
        self.assertEqual(self.client.post("/api/v1/logout", headers=self.bearer(token)).status_code, 204)

    def test_audit_lines_record_login_and_prediction_without_audio_or_password(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            token = self.login().json()["token"]
            self.login(password="wrong-password-value")
            self.predict(self.bearer(token))
            self.client.post("/api/v1/logout", headers=self.bearer(token))
        records = [json.loads(line) for line in output.getvalue().splitlines() if line.startswith("{")]
        events = [(record["event"], record.get("outcome")) for record in records]
        self.assertIn(("login", "success"), events)
        self.assertIn(("login", "failure"), events)
        self.assertIn("logout", [record["event"] for record in records])
        prediction = next(record for record in records if record["event"] == "prediction")
        self.assertEqual(prediction["username"], "demo")
        self.assertEqual(prediction["emotion"], "happy")
        self.assertAlmostEqual(prediction["confidence"], 0.72)
        self.assertNotIn("wrong-password-value", output.getvalue())
        self.assertNotIn("demo123", output.getvalue())
        self.assertNotIn("RIFF", output.getvalue())


class AuthConfigurationTests(unittest.TestCase):
    def test_development_uses_documented_defaults_and_warns(self) -> None:
        with patch.dict(os.environ, _clean_env(), clear=True):
            with self.assertLogs("ser.auth", level="WARNING") as captured:
                config = load_auth_config()
        self.assertEqual((config.username, config.password), (DEV_DEFAULT_USERNAME, DEV_DEFAULT_PASSWORD))
        self.assertTrue(config.using_development_defaults)
        self.assertTrue(any("development demo login defaults" in line for line in captured.output))

    def test_production_refuses_to_start_without_auth_settings(self) -> None:
        with patch.dict(os.environ, _clean_env(SER_ENVIRONMENT="production"), clear=True):
            with self.assertRaises(AuthConfigurationError) as raised:
                create_app()
        self.assertIn("DEMO_USERNAME", str(raised.exception))
        self.assertIn("DEMO_PASSWORD", str(raised.exception))
        self.assertIn("AUTH_SECRET", str(raised.exception))

    def test_production_rejects_a_short_secret(self) -> None:
        env = _clean_env(SER_ENVIRONMENT="production", DEMO_USERNAME="u", DEMO_PASSWORD="p", AUTH_SECRET="short")
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(AuthConfigurationError):
                load_auth_config()

    def test_production_with_full_settings_starts(self) -> None:
        env = _clean_env(SER_ENVIRONMENT="production", DEMO_USERNAME="u", DEMO_PASSWORD="p", AUTH_SECRET=TEST_SECRET)
        with patch.dict(os.environ, env, clear=True):
            config = load_auth_config()
        self.assertFalse(config.using_development_defaults)
        self.assertEqual(config.username, "u")

    def test_verify_rejects_expired_and_malformed_claims_directly(self) -> None:
        token, _ = create_token("demo", TEST_SECRET, now=1000, ttl_seconds=10)
        with self.assertRaises(InvalidTokenError):
            verify_token(token, TEST_SECRET, now=2000)
        self.assertEqual(verify_token(token, TEST_SECRET, now=1005), "demo")
        with self.assertRaises(InvalidTokenError):
            verify_token(None, TEST_SECRET)  # type: ignore[arg-type]
        with self.assertRaises(InvalidTokenError):
            verify_token("é.é", TEST_SECRET)


if __name__ == "__main__":
    unittest.main()
