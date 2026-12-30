import hashlib
import hmac
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

from langchain.agents.middleware import ToolErrorMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt.tool_node import ToolCallRequest

from llama_cpp import Llama
from llama_langchain_chatmodel import LlamaChatModel

import httpx
import pytest
import pytest_asyncio
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain.mcp import MCPAdapter
from looper.loop import IterationReport
from nio import (
    AsyncClient,
    JoinResponse,
    LoginResponse,
    RoomCreateResponse,
    SyncResponse,
)
from testcontainers.core.container import DockerContainer
from testcontainers.core.waiting_utils import wait_for_logs

REGISTRATION_SHARED_SECRET = "*oU;x:ag7F,Ojyu;BdtQ8;Afdi-iMy8ax.jSEMS,rUJeaauu~X"
ALICE_USERNAME = "alice"
ALICE_PASSWORD = "password"
BOT_USERNAME = "bot"
BOT_PASSWORD = "password"

QWEN_MODEL_REPO = "bartowski/Qwen2.5-3B-Instruct-GGUF"
QWEN_MODEL_FILENAME = "Qwen2.5-3B-Instruct-Q4_K_M.gguf"


def register_user(base_url: str, username: str, password: str) -> None:
    nonce_response = httpx.get(
        f"{base_url}/_synapse/admin/v1/register",
        timeout=5,
    )
    nonce_response.raise_for_status()
    nonce = nonce_response.json()["nonce"]

    mac = hmac.new(
        REGISTRATION_SHARED_SECRET.encode(),
        digestmod=hashlib.sha1,
    )
    mac.update(nonce.encode())
    mac.update(b"\x00")
    mac.update(username.encode())
    mac.update(b"\x00")
    mac.update(password.encode())
    mac.update(b"\x00")
    mac.update(b"notadmin")

    register_response = httpx.post(
        f"{base_url}/_synapse/admin/v1/register",
        json={
            "nonce": nonce,
            "username": username,
            "password": password,
            "admin": False,
            "mac": mac.hexdigest(),
        },
        timeout=5,
    )

    if register_response.status_code == 400:
        body = register_response.json()
        if body.get("errcode") == "M_USER_IN_USE":
            return

    register_response.raise_for_status()


@pytest.fixture(scope="session")
def llama_model():
    model = Llama.from_pretrained(
        repo_id=QWEN_MODEL_REPO,
        filename=QWEN_MODEL_FILENAME,
        n_ctx=4096,
        verbose=False,
    )
    try:
        yield model
    finally:
        model.close()


@pytest.fixture(scope="session")
def llama_inference_lock():
    return threading.Lock()


@pytest.fixture(scope="session")
def synapse_url() -> str:
    data_dir = Path(__file__).parent / "synapse-data"

    container = (
        DockerContainer("matrixdotorg/synapse:latest")
        .with_env("SYNAPSE_CONFIG_PATH", "/data/homeserver.yaml")
        .with_copy_into_container(
            data_dir / "homeserver.yaml",
            "/data/homeserver.yaml",
        )
        .with_copy_into_container(
            data_dir / "test.log.config",
            "/data/test.log.config",
        )
        .with_copy_into_container(
            data_dir / "test.signing.key",
            "/data/test.signing.key",
        )
        .with_exposed_ports(8008)
    )

    with container:
        wait_for_logs(
            container,
            "Synapse now listening on TCP port 8008",
            timeout=30,
        )
        host = container.get_container_host_ip()
        port = container.get_exposed_port(8008)
        base_url = f"http://{host}:{port}"
        register_user(base_url, ALICE_USERNAME, ALICE_PASSWORD)
        register_user(base_url, BOT_USERNAME, BOT_PASSWORD)
        yield base_url

@pytest_asyncio.fixture
async def mcp_adapter(synapse_url, room_id, bot):
    async with MCPAdapter(
        {
            "mcpServers": {
                "matrix": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": ["-m", "matrix_bot_mcp"],
                    "cwd": str(Path(__file__).parents[2]),
                    "env": {
                        "HOMESERVER": synapse_url,
                        "USER_ID": bot.user_id,
                        "ROOM_ID": room_id,
                        "ACCESS_TOKEN": bot.access_token,
                        "DEVICE_ID": bot.device_id,
                    },
                }
            }
        }
    ) as adapter:
        yield adapter


@pytest_asyncio.fixture
async def notify_user_tool(mcp_adapter):
    tools = {t.name: t for t in await mcp_adapter.list_tools()}
    tool = tools["notify_user"]

    async def _notify(msg: str) -> Any:
        return await tool.ainvoke({"message": msg})

    return _notify


@pytest.fixture
def dummy_counter():
    calls: list[str] = []

    @tool
    def increment_counter(note: str = "step") -> str:
        """Advance the progress counter by 1 and return the current count."""
        calls.append(note)
        return f"Counter is now {len(calls)}"

    return increment_counter, calls


def on_error(exc: Exception, request: ToolCallRequest) -> str | None:
    error_message = f"`{request.tool_call['name']}` failed with {type(exc).__name__}. Full info: {exc}"
    detail = getattr(exc, "body", None) or getattr(exc, "response", None)
    if detail is not None:
        error_message += f" | status={getattr(exc, 'status_code', '?')} body={detail}"
    print(f"WARNING: Tool failure: {error_message}", file=sys.stderr)
    traceback.print_exception(exc, file=sys.stderr)
    return error_message


@pytest.fixture
def agent_factory(mcp_adapter, llama_model, tmp_path):
    async def _create(checkpointer=None, extra_tools=None):
        mcp_tools = sorted(await mcp_adapter.list_tools(), key=lambda tool: tool.name)
        tools = [*mcp_tools, *(extra_tools or [])]
        model = LlamaChatModel(
            llm=llama_model,
            temperature=0.0,
        )
        return create_deep_agent(
            system_prompt=(
                "You perform one iteration of a goal loop. Follow the user's steps in order. "
                "Each new user message starts a new iteration. Actions in previous iterations "
                "do not count as actions in the current iteration. "
                "Use only tools needed for the task. A successful tool result means that step is done; "
                "do not repeat it or check a file after writing it. "
                "ask_user returns the user's answer: use that answer, do not ask again. "
                "Call notify_user only if the task explicitly asks you to share a message. "
                "Perform the requested actions before reporting; a plan is not a completed action. "
                "Finish each iteration by calling IterationReport with summary, notify_user=false, "
                "and sleep_seconds=0 unless the task asks you to wait. "
                "IterationReport ends this iteration; it is not a notification tool."
            ),
            model=model,
            tools=tools,
            backend=FilesystemBackend(tmp_path),
            middleware=[ToolErrorMiddleware(on_error)],
            response_format=IterationReport,
            checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
        )

    return _create


@pytest_asyncio.fixture
async def agent(agent_factory):
    yield await agent_factory()


@pytest_asyncio.fixture
async def room_id(alice, bot) -> str:
    create_response = await alice.room_create(
        name="Ask user test room",
        invite=[bot.user_id],
    )
    assert isinstance(create_response, RoomCreateResponse), create_response
    join_response = await bot.join(create_response.room_id)
    assert isinstance(join_response, JoinResponse), join_response
    sync_response = await alice.sync()
    assert isinstance(sync_response, SyncResponse), sync_response
    return create_response.room_id


@pytest_asyncio.fixture
async def bot(synapse_url):
    c = AsyncClient(synapse_url, BOT_USERNAME)
    try:
        login = await c.login(BOT_PASSWORD)
        assert isinstance(login, LoginResponse), login
        yield c
    finally:
        await c.close()


@pytest_asyncio.fixture
async def alice(synapse_url):
    c = AsyncClient(synapse_url, ALICE_USERNAME)
    try:
        login = await c.login(ALICE_PASSWORD)
        assert isinstance(login, LoginResponse), login
        yield c
    finally:
        await c.close()
