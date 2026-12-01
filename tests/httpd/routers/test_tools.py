import threading
import time
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from mcp.types import Icon, InitializeResult

from dive_mcp_host.host.errors import LogBufferNotFoundError
from dive_mcp_host.host.tools.echo import (
    ECHO_DESCRIPTION,
    ELICIT_DESCRIPTION,
    IGNORE_DESCRIPTION,
    RAISE_ELICIT_DESCRIPTION,
    URL_ELICIT_DESCRIPTION,
)
from dive_mcp_host.host.tools.log import LogEvent, LogMsg
from dive_mcp_host.host.tools.model_types import ClientState
from dive_mcp_host.httpd.conf.mcp_servers import MCPServerConfig
from dive_mcp_host.httpd.routers.models import SimpleToolInfo
from dive_mcp_host.httpd.routers.tools import McpTool, ToolsResult, list_tools
from dive_mcp_host.httpd.server import DiveHostAPI
from tests import helper


class MockTool:
    """Mock Tool class."""

    def __init__(
        self,
        name: str,
        description: str | None = None,
        enable: bool = True,
        icons: list[Icon] | None = None,
    ):
        self.name = name
        self.description = description
        self.enable = enable
        self.icons = icons


class MockServerInfo:
    """Mock server info class."""

    def __init__(
        self,
        tools=None,
        error=None,
        url: str | None = None,
        initialize_result: InitializeResult | None = None,
        prompts=None,
    ):
        self.tools = tools or []
        self.prompts = prompts or []
        self.url = url
        self.error_str = error
        self.client_status = ClientState.FAILED if error else ClientState.RUNNING
        self.initialize_result = initialize_result


def test_initialized(test_client):
    """Test the GET endpoint."""
    client, _ = test_client
    response = client.get("/api/tools/initialized")
    assert response.status_code == status.HTTP_200_OK


def test_list_tools_no_mock(test_client):
    """Test the GET endpoint."""
    client, _ = test_client
    response = client.get("/api/tools")
    assert response.status_code == status.HTTP_200_OK

    response_data = response.json()
    helper.dict_subset(
        response_data,
        {
            "success": True,
            "message": None,
            "tools": [
                {
                    "name": "echo",
                    "description": "",
                    "enabled": True,
                    "error": None,
                    "tools": [
                        {
                            "name": "echo",
                            "description": ECHO_DESCRIPTION,
                        },
                        {
                            "name": "ignore",
                            "description": IGNORE_DESCRIPTION,
                        },
                        {
                            "name": "elicit",
                            "description": ELICIT_DESCRIPTION,
                        },
                        {
                            "name": "raise_elicit",
                            "description": RAISE_ELICIT_DESCRIPTION,
                        },
                        {
                            "name": "url_elicit",
                            "description": URL_ELICIT_DESCRIPTION,
                        },
                    ],
                }
            ],
        },
    )
    assert len(response_data.get("tools", [])) == 1
    tools = {tool["name"]: tool for tool in response_data.get("tools", [])}
    assert len(tools.get("echo", {}).get("icons", [])) == 1
    assert len(tools.get("ignore", {}).get("icons", [])) == 0


@patch(
    "dive_mcp_host.httpd.server.DiveHostAPI.local_file_cache", new_callable=PropertyMock
)
@patch(
    "dive_mcp_host.host.tools.ToolManager.mcp_server_info", new_callable=PropertyMock
)
def test_list_tools_mock_cache(
    mock_mcp_server_info, mock_local_file_cache, test_client
):
    """Test the GET endpoint without cache."""
    (client, _) = test_client
    mock_mcp_server_info.return_value = {
        "test_tool": MockServerInfo(
            url="http://localhost:8080/mcp",
            tools=[
                MockTool(
                    name="test_tool", description="Test tool description", enable=True
                )
            ],
        )
    }
    mocked_cache = MagicMock()
    mocked_cache.get = MagicMock(return_value=None)
    mock_local_file_cache.return_value = mocked_cache
    response = client.get("/api/tools")
    assert response.status_code == status.HTTP_200_OK

    response_data = cast(dict[str, Any], response.json())
    response_data["tools"] = sorted(response_data["tools"], key=lambda x: x["name"])
    helper.dict_subset(
        response_data,
        {
            "success": True,
            "message": None,
            "tools": [
                {  # echo is still in server list, but it was not in mcp_server_info
                    "name": "echo",
                    "description": "",
                    "enabled": False,
                    "tools": [],
                    "url": None,
                    "error": None,
                },
                {
                    "name": "test_tool",
                    "tools": [
                        {"name": "test_tool", "description": "Test tool description"}
                    ],
                    "description": "",
                    "enabled": True,
                    "url": "http://localhost:8080/mcp",
                    "error": None,
                },
            ],
        },
    )


def test_tools_result_serialization():
    """Test that ToolsResult can be properly serialized."""
    # Create a sample response
    response = ToolsResult(
        success=True,
        message=None,
        tools=[
            McpTool(
                name="test_tool",
                tools=[SimpleToolInfo(name="test", description="Test function")],
                description="Test tool description",
                enabled=True,
                error=None,
                icon="",
                status=ClientState.RUNNING,
            ),
        ],
    )

    response_dict = response.model_dump(by_alias=True)

    helper.dict_subset(
        response_dict,
        {
            "success": True,
            "tools": [
                {
                    "name": "test_tool",
                    "description": "Test tool description",
                    "enabled": True,
                    "error": None,
                    "tools": [
                        {
                            "name": "test",
                            "description": "Test function",
                        },
                    ],
                },
            ],
        },
    )


@pytest.mark.asyncio
@patch("dive_mcp_host.httpd.routers.tools.list_tools")
async def test_list_tools_with_error(mock_list_tools, test_client):
    """Test list_tools function with server error."""
    _, app = test_client

    # Mock return value
    mock_list_tools.return_value = ToolsResult(
        success=True,
        message=None,
        tools=[
            McpTool(
                name="error_server",
                tools=[],
                description="",
                enabled=True,
                error="Test error",
                icon="",
                status=ClientState.FAILED,
            ),
        ],
    )

    response = await mock_list_tools(app)
    response_dict = response.model_dump(by_alias=True)

    helper.dict_subset(
        response_dict,
        {
            "success": True,
            "tools": [
                {
                    "name": "error_server",
                    "tools": [],
                    "description": "",
                    "enabled": True,
                    "error": "Test error",
                },
            ],
        },
    )
    mock_list_tools.assert_called_once_with(app)


@pytest.mark.asyncio
@patch("dive_mcp_host.httpd.routers.tools.list_tools")
async def test_list_tools_with_no_config(mock_list_tools, test_client):
    """Test list_tools function with no configuration."""
    _, app = test_client

    # Mock return value
    mock_list_tools.return_value = ToolsResult(success=True, message=None, tools=[])

    # Call API endpoint test
    response = await mock_list_tools(app)

    # Verify results
    assert response.success is True
    assert isinstance(response.tools, list)
    assert len(response.tools) == 0

    # Verify mock was called
    mock_list_tools.assert_called_once_with(app)


@pytest.mark.asyncio
@patch(
    "dive_mcp_host.httpd.conf.mcp_servers.MCPServerManager.get_current_config",
)
async def test_list_tools_with_missing_server_not_in_cache(
    mock_current_config,
    test_client,
):
    """Test list_tools function with missing server not in cache."""
    _, app = test_client

    # Create Mock configuration
    config_mock = AsyncMock()
    config_mock.mcp_servers = {
        "missing_server": MCPServerConfig(command="123"),
    }
    mock_current_config.return_value = config_mock

    response = await list_tools(app)
    response_dict = response.model_dump(by_alias=True)
    response_dict["tools"] = sorted(response_dict["tools"], key=lambda x: x["name"])
    helper.dict_subset(
        response_dict,
        {
            "success": True,
            "tools": [
                {
                    "name": "echo",
                    "description": "",
                    "enabled": True,
                    "error": None,
                    "tools": [
                        {
                            "name": "echo",
                            "description": ECHO_DESCRIPTION,
                        },
                        {
                            "name": "ignore",
                            "description": IGNORE_DESCRIPTION,
                        },
                        {
                            "name": "elicit",
                            "description": ELICIT_DESCRIPTION,
                        },
                        {
                            "name": "raise_elicit",
                            "description": RAISE_ELICIT_DESCRIPTION,
                        },
                        {
                            "name": "url_elicit",
                            "description": URL_ELICIT_DESCRIPTION,
                        },
                    ],
                },
                {
                    "name": "missing_server",
                    "tools": [],
                    "description": "",
                    "enabled": False,
                    "error": None,
                },
            ],
        },
    )


def test_empty_tools_result():
    """Test empty ToolsResult serialization."""
    response = ToolsResult(success=True, message=None, tools=[])
    response_dict = response.model_dump(by_alias=True)

    assert "success" in response_dict
    assert response_dict["success"] is True
    assert "tools" in response_dict
    assert isinstance(response_dict["tools"], list)
    assert len(response_dict["tools"]) == 0

    assert "message" in response_dict
    assert response_dict["message"] is None


def test_tools_cache_after_update(test_client):
    """Test that tools cache is updated after various config updates."""
    client, _ = test_client
    conf = {
        "mcpServers": {
            "echo": {
                "transport": "stdio",
                "enabled": True,
                "command": "python",
                "args": ["-m", "dive_mcp_host.host.tools.echo", "--transport=stdio"],
            },
            "missing_server": {
                "transport": "stdio",
                "enabled": True,
                "command": "no-such-command",
            },
        }
    }
    assert (
        client.post("/api/config/mcpserver", json=conf).status_code
        == status.HTTP_200_OK
    )
    response = client.get("/api/tools")
    assert response.status_code == status.HTTP_200_OK
    first_time = cast(dict[str, Any], response.json())
    # we can have 2 tools even missing_server is failed to load
    first_time["tools"] = sorted(first_time["tools"], key=lambda x: x["name"])
    assert len(first_time["tools"]) == 2

    conf = {
        "mcpServers": {
            "echo": {
                "transport": "stdio",
                "enabled": False,
                "command": "python",
                "args": ["-m", "dive_mcp_host.host.tools.echo", "--transport=stdio"],
            },
            "missing_server": {
                "transport": "stdio",
                "enabled": False,
                "command": "no-such-command",
            },
        }
    }
    assert (
        client.post("/api/config/mcpserver", json=conf).status_code
        == status.HTTP_200_OK
    )
    response = client.get("/api/tools")
    assert response.status_code == status.HTTP_200_OK
    # Even when all servers are disabled, we can still see them from the cache
    for tool in first_time["tools"]:
        tool["enabled"] = False  # all servers are disabled
    confirm = response.json()
    confirm["tools"] = sorted(confirm["tools"], key=lambda x: x["name"])
    assert first_time == confirm


@contextmanager
def _notify_on_log_buffer_not_found(app: DiveHostAPI) -> Iterator[threading.Event]:
    """Yield an event set once a log stream fails to find its log buffer.

    Tests that add a server while a log stream is waiting for it wait on
    this event first, so the stream is guaranteed to emit STREAMING_ERROR
    before the server registers.
    """
    log_manager = app.dive_host["default"].log_manager
    original = log_manager.listen_log
    not_found = threading.Event()

    @asynccontextmanager
    async def listen_log(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        try:
            async with original(*args, **kwargs) as listener:
                yield listener
        except LogBufferNotFoundError:
            not_found.set()
            raise

    with patch.object(log_manager, "listen_log", listen_log):
        yield not_found


def test_stream_logs_notfound(test_client: tuple[TestClient, DiveHostAPI]):
    """Test stream_logs function with not found server."""
    client, _ = test_client
    response = client.post("/api/tools/logs/stream", json={"names": ["missing_server"]})
    for line in response.iter_lines():
        content = line.removeprefix("data: ")
        if content in ("[DONE]", ""):
            continue

        data = LogMsg.model_validate_json(content)
        assert data.event == LogEvent.STREAMING_ERROR
        assert data.body == "Error streaming logs: Log buffer missing_server not found"
        assert data.mcp_server_name == "missing_server"


def test_stream_logs_notfound_wait(test_client: tuple[TestClient, DiveHostAPI]):
    """Test stream_logs before log buffer is registered."""
    client, app = test_client

    def update_tools(not_found: threading.Event):
        assert not_found.wait(timeout=30)
        response = client.post(
            "/api/config/mcpserver",
            json={
                "mcpServers": {
                    "missing_server": {
                        "transport": "stdio",
                        "enabled": True,
                        "command": "python",
                        "args": [
                            "-m",
                            "dive_mcp_host.host.tools.echo",
                            "--transport=stdio",
                        ],
                    }
                }
            },
        )
        assert response.status_code == status.HTTP_200_OK

    with (
        _notify_on_log_buffer_not_found(app) as not_found,
        ThreadPoolExecutor(1) as executor,
    ):
        update = executor.submit(update_tools, not_found)
        response = client.post(
            "/api/tools/logs/stream",
            json={
                "names": ["missing_server"],
                "stop_on_notfound": False,
                "max_retries": 20,
                "stream_until": "running",
            },
        )
        responses: list[LogMsg] = []
        for line in response.iter_lines():
            content = line.removeprefix("data: ")
            if content in ("[DONE]", ""):
                continue

            data = LogMsg.model_validate_json(content)
            responses.append(data)
        update.result()

        assert len(responses) >= 3
        # Final event must be the successful transition to RUNNING.
        assert responses[-1].event == LogEvent.STATUS_CHANGE
        assert responses[-1].client_state == ClientState.RUNNING

        # At least one STREAMING_ERROR is emitted before the server comes up.
        streaming_error_indices = [
            i for i, r in enumerate(responses) if r.event == LogEvent.STREAMING_ERROR
        ]
        assert streaming_error_indices, "expected at least one STREAMING_ERROR"

        # Everything between the last STREAMING_ERROR and the final
        # STATUS_CHANGE is stderr from the MCP server during init. The exact
        # count depends on what the server logs (e.g. one line per JSON-RPC
        # request processed), so don't pin it.
        init_stderr = responses[streaming_error_indices[-1] + 1 : -1]
        assert init_stderr, "expected at least one STDERR event during init"
        for r in init_stderr:
            assert r.event == LogEvent.STDERR
            assert r.client_state == ClientState.INIT


def test_stream_logs_name_with_slash(test_client: tuple[TestClient, DiveHostAPI]):
    """Test stream_logs before log buffer is registered."""
    client, app = test_client

    def update_tools(not_found: threading.Event):
        assert not_found.wait(timeout=30)
        response = client.post(
            "/api/config/mcpserver",
            json={
                "mcpServers": {
                    "name/with/slash": {
                        "transport": "stdio",
                        "enabled": True,
                        "command": "python",
                        "args": [
                            "-m",
                            "dive_mcp_host.host.tools.echo",
                            "--transport=stdio",
                        ],
                    }
                }
            },
        )
        assert response.status_code == status.HTTP_200_OK

    with (
        _notify_on_log_buffer_not_found(app) as not_found,
        ThreadPoolExecutor(1) as executor,
    ):
        update = executor.submit(update_tools, not_found)
        response = client.post(
            "/api/tools/logs/stream",
            json={
                "names": ["name/with/slash"],
                "stop_on_notfound": False,
                "max_retries": 20,
                "stream_until": "running",
            },
        )
        responses: list[LogMsg] = []
        for line in response.iter_lines():
            content = line.removeprefix("data: ")
            if content in ("[DONE]", ""):
                continue

            data = LogMsg.model_validate_json(content)
            responses.append(data)
        update.result()

        assert len(responses) >= 3
        assert responses[-1].event == LogEvent.STATUS_CHANGE
        assert responses[-1].client_state == ClientState.RUNNING

        streaming_error_indices = [
            i for i, r in enumerate(responses) if r.event == LogEvent.STREAMING_ERROR
        ]
        assert streaming_error_indices, "expected at least one STREAMING_ERROR"

        init_stderr = responses[streaming_error_indices[-1] + 1 : -1]
        assert init_stderr, "expected at least one STDERR event during init"
        for r in init_stderr:
            assert r.event == LogEvent.STDERR
            assert r.client_state == ClientState.INIT


def test_stream_multiple_logs(test_client: tuple[TestClient, DiveHostAPI]):
    """Test streaming multiple server logs."""
    client, _ = test_client

    def setup_multiple_servers():
        time.sleep(1)
        response = client.post(
            "/api/config/mcpserver",
            json={
                "mcpServers": {
                    "echo": {
                        "transport": "stdio",
                        "enabled": True,
                        "command": "python",
                        "args": [
                            "-m",
                            "dive_mcp_host.host.tools.echo",
                            "--transport=stdio",
                        ],
                    },
                    "server_two": {
                        "transport": "stdio",
                        "enabled": True,
                        "command": "python",
                        "args": [
                            "-m",
                            "dive_mcp_host.host.tools.echo",
                            "--transport=stdio",
                        ],
                    },
                }
            },
        )
        assert response.status_code == status.HTTP_200_OK

    with ThreadPoolExecutor(1) as executer:
        executer.submit(setup_multiple_servers)
        response = client.post(
            "/api/tools/logs/stream",
            json={
                "names": ["echo", "server_two"],
                "stream_until": "running",
                "stop_on_notfound": False,
                "max_retries": 5,
            },
        )
        responses: list[LogMsg] = []
        server_names: set[str] = set()
        servers_reached_running: set[str] = set()

        for line in response.iter_lines():
            content = line.removeprefix("data: ")
            if content in ("[DONE]", ""):
                continue

            data = LogMsg.model_validate_json(content)
            responses.append(data)
            server_names.add(data.mcp_server_name)

            if data.client_state == ClientState.RUNNING:
                servers_reached_running.add(data.mcp_server_name)

        assert len(responses) > 0, "Should receive logs"
        assert len(server_names) >= 2, "Should receive logs from multiple servers"
        assert "echo" in server_names or "server_two" in server_names

        running_states = [r for r in responses if r.client_state == ClientState.RUNNING]
        assert len(running_states) >= 2, "Should have at least 2 servers reach RUNNING"
        assert len(servers_reached_running) >= 2, (
            "At least 2 different servers should reach RUNNING state"
        )


def test_unauthorized_status(test_client_with_weather: tuple[TestClient, DiveHostAPI]):
    """Test unauthorized status."""
    client, _ = test_client_with_weather
    response = client.get("/api/tools")
    assert response.status_code == status.HTTP_200_OK
    response_data = response.json()
    assert response_data["success"] is True
    weather = next(
        (tool for tool in response_data["tools"] if tool["name"] == "weather"), None
    )
    assert weather is not None
    assert weather["enabled"] is True
    assert weather["error"] is not None
    assert weather["status"] == ClientState.UNAUTHORIZED
    assert weather["tools"] == []


def test_elicitation_respond_not_found(test_client: tuple[TestClient, DiveHostAPI]):
    """Test elicitation respond with non-existent request ID."""
    client, _ = test_client
    response = client.post(
        "/api/tools/elicitation/respond",
        json={
            "request_id": "nonexistent_id",
            "action": "accept",
            "content": {"name": "test"},
        },
    )
    assert response.status_code == status.HTTP_200_OK
    response_data = response.json()
    assert response_data["success"] is True
    assert response_data["found"] is False


def test_elicitation_respond_with_pending_request(
    test_client: tuple[TestClient, DiveHostAPI],
):
    """Test elicitation respond with a pending request."""
    client, app = test_client

    # Create a pending elicitation request
    elicitation_manager = app.dive_host["default"].elicitation_manager
    request_id, future = elicitation_manager.create_request(
        message="Please enter your name",
        requested_schema={"type": "object", "properties": {"name": {"type": "string"}}},
    )

    # Respond to the request
    response = client.post(
        "/api/tools/elicitation/respond",
        json={
            "request_id": request_id,
            "action": "accept",
            "content": {"name": "John"},
        },
    )
    assert response.status_code == status.HTTP_200_OK
    response_data = response.json()
    assert response_data["success"] is True
    assert response_data["found"] is True

    # Verify the future was resolved
    assert future.done()
    result = future.result()
    assert result.action == "accept"
    assert result.content == {"name": "John"}


def test_elicitation_respond_decline(test_client: tuple[TestClient, DiveHostAPI]):
    """Test elicitation respond with decline action."""
    client, app = test_client

    # Create a pending elicitation request
    elicitation_manager = app.dive_host["default"].elicitation_manager
    request_id, future = elicitation_manager.create_request(
        message="Confirm action",
        requested_schema={
            "type": "object",
            "properties": {"confirm": {"type": "boolean"}},
        },
    )

    # Respond with decline
    response = client.post(
        "/api/tools/elicitation/respond",
        json={
            "request_id": request_id,
            "action": "decline",
            "content": None,
        },
    )
    assert response.status_code == status.HTTP_200_OK
    response_data = response.json()
    assert response_data["success"] is True
    assert response_data["found"] is True

    # Verify the future was resolved with decline
    assert future.done()
    result = future.result()
    assert result.action == "decline"
    assert result.content is None


def test_elicitation_respond_cancel(test_client: tuple[TestClient, DiveHostAPI]):
    """Test elicitation respond with cancel action."""
    client, app = test_client

    # Create a pending elicitation request
    elicitation_manager = app.dive_host["default"].elicitation_manager
    request_id, future = elicitation_manager.create_request(
        message="Input required",
        requested_schema={"type": "object"},
    )

    # Respond with cancel
    response = client.post(
        "/api/tools/elicitation/respond",
        json={
            "request_id": request_id,
            "action": "cancel",
        },
    )
    assert response.status_code == status.HTTP_200_OK
    response_data = response.json()
    assert response_data["success"] is True
    assert response_data["found"] is True

    # Verify the future was resolved with cancel
    assert future.done()
    result = future.result()
    assert result.action == "cancel"
