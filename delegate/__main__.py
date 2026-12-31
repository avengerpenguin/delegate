import asyncio
import base64
import hashlib
import os
import sys
from io import BytesIO
from pathlib import Path

import yaml
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, LocalShellBackend, StateBackend
from fastmcp import Client
from github import Auth, GithubException, GithubIntegration
from github.Installation import Installation
from langchain.agents.middleware import ToolErrorMiddleware
from langchain.mcp import MCPAdapter
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from nio import (
    AsyncClient,
    AsyncClientConfig,
    JoinedMembersError,
    JoinedMembersResponse,
    JoinedRoomsError,
    JoinedRoomsResponse,
    LoginError,
    LoginResponse,
    RoomCreateError,
    RoomCreateResponse,
    RoomMember,
    RoomPreset,
    UploadError,
)
from pydantic import BaseModel
from typer import Typer

from .loop import IterationReport, on_error, run_goal_loop
from .store import SqliteGoalStore

MCP_REQUEST_TIMEOUT_SECONDS = 3600

app = Typer()


class Profile(BaseModel):
    name: str
    user_id: str
    model: str
    system: str
    avatar: str | None = None
    mcp: dict | None = None


def get_failing_repos(installation: Installation):
    failing_repos = []

    # Replace with g.get_user().get_repos() for personal repos,
    # or g.get_organization("ORG_NAME").get_repos() for an organisation
    for repo in installation.get_repos():
        if repo.archived:
            continue

        try:
            # 1. Get the latest commit on the default branch
            commit = repo.get_commit(repo.default_branch)

            # 2. Check legacy Commit Statuses (e.g. Jenkins, external webhooks)
            combined_status = commit.get_combined_status()
            status_failed = combined_status.state in ("failure", "error")

            # 3. Check GitHub Actions / Check Runs (latest runs only)
            check_runs = commit.get_check_runs(filter="latest")
            checks_failed = any(
                run.conclusion in ("failure", "timed_out", "action_required")
                for run in check_runs
            )

            if status_failed or checks_failed:
                failing_repos.append(repo.full_name)
                print(f"❌ {repo.full_name} ({repo.default_branch})")

        except GithubException as e:
            # Handles empty repositories (409 Conflict / 404 Not Found)
            if e.status in (404, 409):
                continue
            raise

    return failing_repos


def load_github_app_credentials() -> tuple[int, int, str]:
    app_id_text = os.environ["GITHUB_APP_ID"]
    installation_id_text = os.environ["GITHUB_INSTALLATION_ID"]
    private_key = os.environ["GITHUB_PRIVATE_KEY"]
    try:
        app_id = int(app_id_text)
    except ValueError:
        raise SystemExit("GITHUB_APP_ID secret must contain an integer") from None
    try:
        installation_id = int(installation_id_text)
    except ValueError:
        raise SystemExit(
            "GITHUB_INSTALLATION_ID secret must contain an integer"
        ) from None
    if app_id <= 0:
        raise SystemExit("GITHUB_APP_ID secret must contain a positive integer")
    if installation_id <= 0:
        raise SystemExit(
            "GITHUB_INSTALLATION_ID secret must contain a positive integer"
        )
    return app_id, installation_id, private_key


async def get_or_create_dm_room(client):
    # rooms = self.client.rooms
    rooms_response: JoinedRoomsResponse | JoinedRoomsError = await client.joined_rooms()
    match rooms_response:
        case JoinedRoomsError():
            raise RuntimeError(f"Failed to list joined rooms: {rooms_response.message}")
        case _ as rooms_response:
            room_ids = set(rooms_response.rooms)

    print("Found rooms: " + ", ".join(room_ids), file=sys.stderr)

    my_user_id = os.environ["MY_MATRIX_ID"]
    chosen_room = None
    for room_id in room_ids:
        members_response: (
            JoinedMembersResponse | JoinedMembersError
        ) = await client.joined_members(room_id)

        match members_response:
            case JoinedMembersError():
                raise RuntimeError(
                    f"Failed to list members in room {room_id}: {members_response.message}"
                )
            case _ as members_response:
                members: list[RoomMember] = members_response.members

        member_ids = [member.user_id for member in members]

        print(
            f"Checking room: {room_id} {member_ids}",
            file=sys.stderr,
        )
        if len(members) == 2 and my_user_id in member_ids:
            chosen_room = room_id
            break

    for rid in room_ids:
        if rid != chosen_room:
            print(f"Leaving room: {rid}", file=sys.stderr)
            await client.room_leave(rid)

    if chosen_room:
        print(f"Found existing DM room: {chosen_room}, {members}", file=sys.stderr)
        return chosen_room

    # No DM found → create one
    response: RoomCreateResponse | RoomCreateError = await client.room_create(
        is_direct=True,
        invite=[my_user_id],
        preset=RoomPreset.trusted_private_chat,
    )
    match response:
        case RoomCreateError():
            raise RuntimeError(f"Failed to create DM: {response}")
        case _ as response:
            print(f"Created new DM room: {response.room_id}", file=sys.stderr)
            room_id = response.room_id

    # Give Matrix a moment to register the room
    await asyncio.sleep(1)

    return room_id


async def print_notify(msg: str) -> None:
    print(f"[NOTIFY] {msg}")


async def main(profile: Profile, client: AsyncClient):
    login_success: LoginResponse | LoginError = await client.login(
        password=os.environ["BOT_PASSWORD"]
    )
    match login_success:
        case LoginError():
            raise RuntimeError(
                f"Login failed: {login_success.status_code} {login_success.message}",
            )
        case _ as login_success:
            access_token = login_success.access_token

    if profile.avatar:
        avatar_bytes: bytes = base64.b64decode(
            profile.avatar.split(",", 1)[1], validate=True
        )
        file_name = hashlib.sha1(avatar_bytes).hexdigest()
        upload_response, _ = await client.upload(
            BytesIO(avatar_bytes),
            content_type="image/png",
            filename=f"{file_name}.png",
            filesize=len(avatar_bytes),
        )
        if isinstance(upload_response, UploadError):
            print(f"Avatar upload failed: {upload_response.message}", file=sys.stderr)
        else:
            mxc_url = upload_response.content_uri
            print(
                f"Avatar uploaded successfully with MXC URL: {mxc_url}", file=sys.stderr
            )
            await client.set_avatar(mxc_url)

    room_id = await get_or_create_dm_room(client)
    await client.set_displayname(profile.name)

    app_id, installation_id, private_key = load_github_app_credentials()
    app_auth = Auth.AppAuth(app_id, private_key)
    integration = GithubIntegration(auth=app_auth)
    installation: Installation = integration.get_app_installation(installation_id)
    token = integration.get_access_token(installation_id).token
    # os.environ["GITHUB_TOKEN"] = token

    model = ChatOpenAI(
        model=profile.model,
        streaming=True,
        stream_usage=True,
        stream_chunk_timeout=900,
        timeout=900,
        max_tokens=64000,
    )

    mcp_config = {
        **(profile.mcp or {}),
        "matrix": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "matrix_bot_mcp"],
            "env": {
                "HOMESERVER": os.environ["HOMESERVER"],
                "USER_ID": profile.user_id,
                "ROOM_ID": room_id,
                "ACCESS_TOKEN": access_token,
                "DEVICE_ID": "delegate",
            },
        },
    }

    servers = {
        name: {
            **{k: v for k, v in server.items() if k != "transport"},
            **(
                {"command": os.path.expandvars(server["command"])}
                if "command" in server
                else {}
            ),
            **(
                {"args": [os.path.expandvars(arg) for arg in server["args"]]}
                if "args" in server
                else {}
            ),
            **(
                {
                    "headers": {
                        k: os.path.expandvars(v) for k, v in server["headers"].items()
                    }
                }
                if "headers" in server
                else {}
            ),
            **(
                {"env": {k: os.path.expandvars(v) for k, v in server["env"].items()}}
                if "env" in server
                else {}
            ),
        }
        for name, server in mcp_config.items()
    }
    state_dir = Path(".delegate") / profile.name
    state_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir = state_dir / "workspace"
    workspace_dir.mkdir(parents=True, exist_ok=True)

    goal_store = SqliteGoalStore(state_dir / "goals.db")

    async with (
        MCPAdapter(
            Client({"mcpServers": servers}, timeout=MCP_REQUEST_TIMEOUT_SECONDS)
        ) as adapter,
        AsyncSqliteSaver.from_conn_string(
            str(state_dir / "checkpointer.db")
        ) as checkpointer,
    ):
        tools = sorted(await adapter.list_tools(), key=lambda tool: tool.name)
        tools_by_name = {t.name: t for t in tools}

        async def matrix_notify(msg: str) -> None:
            await tools_by_name["notify_user"].ainvoke({"message": msg})

        backend = CompositeBackend(
            default=LocalShellBackend(
                root_dir="/",
                inherit_env=False,
                # or True if you intentionally expose env vars to tools
                env={
                    "PATH": os.environ["PATH"],
                    "HOME": str(workspace_dir.resolve()),
                    "GITHUB_TOKEN": token,
                },
                virtual_mode=True,
            ),
            routes={
                "/conversation_history/": StateBackend(),
                "/large_tool_results/": StateBackend(),
            },
        )

        agent = create_deep_agent(
            system_prompt=profile.system
            + f"\n\nYour repositories live under {workspace_dir.resolve()}—always scope ls, glob, and grep to that directory."
            + "\nAlways use read_file and edit_file to read and modify files—never use execute with python3 << 'PYEOF', sed, or heredocs to edit code.",
            model=model,
            tools=tools,
            backend=backend,
            middleware=[ToolErrorMiddleware(on_error)],
            response_format=IterationReport,
            checkpointer=checkpointer,
        )

        failing = await asyncio.to_thread(get_failing_repos, installation)
        await run_goal_loop(
            name=(
                "Find and fix via PR all repos with failing checks on the default branch. "
                "If a PR exists, notify the user via tools to get them to merge it as you cannot merge yourself. "
                "Make sure to check CI checks and comments on PRs in case there's feedback. "
                f"Repos known to be failing: {', '.join(failing)}\n\n"
                "Note any Python repo might need modernising to follow patterns in the standard template at avengerpenguin/python-template\n"
                "Ensure you do `pre-commit install` on any fresh git checkout that uses pre-commit.\n"
                "Use ask_user or notify_user to nudge the user to approve, review or close stale PRs. After doing this you might want to stop and response with a suitable sleep to give the user time to review."
            ),
            agent=agent,
            check_goal=lambda: asyncio.to_thread(
                lambda: len(get_failing_repos(installation)) == 0
            ),
            notify=matrix_notify,
            store=goal_store,
            thread_id=f"{profile.name}-failing-repos-2",
        )


@app.command()
def run(profile_path: Path) -> None:
    with open(profile_path) as profile_file:
        profile: Profile = Profile(**yaml.safe_load(profile_file))

    client = AsyncClient(
        os.environ["HOMESERVER"],
        profile.user_id,
        device_id=f"delegate-{profile.name}",
        config=AsyncClientConfig(
            max_limit_exceeded=10,
            max_timeouts=10,
            max_timeout_retry_wait_time=60,
            backoff_factor=2,
        ),
    )
    try:
        asyncio.run(main(profile, client))
    finally:
        asyncio.run(client.close())


if __name__ == "__main__":
    app()
