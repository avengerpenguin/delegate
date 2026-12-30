import asyncio

from llama_langchain_chatmodel import LlamaChatModel

import pytest
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents import create_agent
from looper.loop import run_goal_loop


async def print_notify(msg: str) -> None:
    print(f"[NOTIFY] {msg}")



@pytest.mark.asyncio
async def test_simple_file_creation(mcp_adapter, agent, tmp_path):
    joke_file = tmp_path / "joke.md"

    assert await run_goal_loop(
            f"Write a joke about programming and save it in /joke.md",
            agent,
            lambda: asyncio.to_thread(joke_file.exists),
            notify=print_notify,
            max_iterations=3,
        )

    assert len(joke_file.read_text()) > 5


@pytest.mark.asyncio
async def test_multi_iteration_staged_goal(llama_model, tmp_path):
    # Start with a clean inference context even when another spec used this model.
    llama_model.reset()
    agent = create_agent(
        model=LlamaChatModel(llm=llama_model, temperature=0.0),
        middleware=[
            FilesystemMiddleware(
                backend=FilesystemBackend(tmp_path),
                tools=["read_file", "write_file"],
            ),
        ],
    )
    instruction_file = tmp_path / "status.txt"
    first_file = tmp_path / "first.txt"
    second_file = tmp_path / "second.txt"
    second_task_released = False

    instruction_file.write_text('write_file(file_path="/first.txt", content="one")\n')

    async def check_goal() -> bool:
        nonlocal second_task_released
        if not first_file.exists():
            return False
        assert first_file.read_text() == "one"

        if not second_task_released:
            assert not second_file.exists()
            instruction_file.write_text('write_file(file_path="/second.txt", content="two")\n')
            second_task_released = True
            # The new instruction must be picked up by another agent invocation.
            return False

        return second_file.exists() and second_file.read_text() == "two"

    assert await run_goal_loop(
        name=(
            "Use read_file to read /status.txt, then call write_file with the file_path "
            "and content specified there. After one successful write_file, reply Done."
        ),
        agent=agent,
        check_goal=check_goal,
        notify=print_notify,
        max_iterations=3,
    )

    assert second_task_released
    assert second_file.read_text() == "two"
