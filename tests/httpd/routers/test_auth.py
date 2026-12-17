import io
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from dive_mcp_host.httpd._main import read_auth_token_from_stdin
from dive_mcp_host.httpd.app import DiveHostAPI, create_app
from dive_mcp_host.httpd.conf.arguments import Arguments
from dive_mcp_host.httpd.conf.httpd_service import ServiceManager
from dive_mcp_host.internal_tools.runtime import get_httpd_auth_headers

from .conftest import ConfigFileNames

TOKEN = "s3cr3t-token"  # noqa: S105
CORS_ORIGIN = "http://dive.local"
PROTECTED = "/api/config/mcpserver"
OAUTH_CALLBACK = "/api/tools/login/oauth/callback"


def _make_app(config_files: ConfigFileNames, token: str | None) -> DiveHostAPI:
    service_manager = ServiceManager(config_files.service_config_file)
    service_manager.initialize()
    assert service_manager.current_setting is not None
    service_manager.current_setting.cors_origin = CORS_ORIGIN
    app = create_app(service_manager, auth_token=token)
    app.set_status_report_info(listen="127.0.0.1")
    app.set_listen_port(61990)
    return app


@pytest.fixture
def auth_client(
    config_files: ConfigFileNames,
) -> Generator[TestClient, None, None]:
    """Client for an app that requires TOKEN."""
    app = _make_app(config_files, TOKEN)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def open_client(
    config_files: ConfigFileNames,
) -> Generator[TestClient, None, None]:
    """Client for an app started without a token."""
    app = _make_app(config_files, None)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_missing_token(auth_client: TestClient):
    """Requests without a token are rejected."""
    resp = auth_client.get(PROTECTED)
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"
    assert resp.json() == {"success": False, "message": "Unauthorized"}

    resp = auth_client.post(PROTECTED, json={"mcpServers": {}})
    assert resp.status_code == 401


@pytest.mark.parametrize(
    "header",
    [
        "Bearer wrong",
        f"Bearer {TOKEN}x",
        f"Basic {TOKEN}",
        TOKEN,
        "Bearer ",
    ],
)
def test_wrong_token(auth_client: TestClient, header: str):
    """Requests with a wrong token or scheme are rejected."""
    resp = auth_client.get(PROTECTED, headers={"Authorization": header})
    assert resp.status_code == 401


def test_correct_token(auth_client: TestClient):
    """Requests with the right token pass through."""
    resp = auth_client.get(PROTECTED, headers={"Authorization": f"Bearer {TOKEN}"})
    assert resp.status_code == 200
    resp = auth_client.get(PROTECTED, headers={"Authorization": f"bearer {TOKEN}"})
    assert resp.status_code == 200


def test_unauthorized_has_cors_headers(auth_client: TestClient):
    """401 responses carry CORS headers so the frontend can read the status."""
    resp = auth_client.get(PROTECTED, headers={"Origin": CORS_ORIGIN})
    assert resp.status_code == 401
    assert resp.headers["access-control-allow-origin"] == CORS_ORIGIN


def test_preflight_without_token(auth_client: TestClient):
    """CORS preflight requests do not need a token."""
    resp = auth_client.options(
        PROTECTED,
        headers={
            "Origin": CORS_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == CORS_ORIGIN


def test_oauth_callback_without_token(auth_client: TestClient):
    """The OAuth callback is reachable without a token."""
    resp = auth_client.get(OAUTH_CALLBACK, params={"code": "c", "state": "unknown"})
    assert resp.status_code != 401
    assert "Invalid OAuth state" in resp.text

    # Only GET is exempted.
    resp = auth_client.post(OAUTH_CALLBACK)
    assert resp.status_code == 401


def test_no_token_configured(open_client: TestClient):
    """Without a token the API is not authenticated."""
    resp = open_client.get(PROTECTED)
    assert resp.status_code == 200
    assert get_httpd_auth_headers() == {}


def test_self_call_headers(auth_client: TestClient):
    """In-process tools calling the API get the token header."""
    assert get_httpd_auth_headers() == {"Authorization": f"Bearer {TOKEN}"}


def test_auth_token_stdin_flag():
    """The flag defaults to off."""
    assert Arguments.parse_args([]).auth_token_stdin is False
    assert Arguments.parse_args(["--auth_token_stdin"]).auth_token_stdin is True


def test_read_auth_token_from_stdin(monkeypatch: pytest.MonkeyPatch):
    """Only the first line is used, stripped."""
    monkeypatch.setattr("sys.stdin", io.StringIO(f"  {TOKEN} \nsecond line\n"))
    assert read_auth_token_from_stdin() == TOKEN


@pytest.mark.parametrize("stdin", ["", "\n", "   \n"])
def test_read_auth_token_from_stdin_empty(monkeypatch: pytest.MonkeyPatch, stdin: str):
    """EOF or an empty line exits with a non-zero status."""
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    with pytest.raises(SystemExit) as exc:
        read_auth_token_from_stdin()
    assert exc.value.code == 1
