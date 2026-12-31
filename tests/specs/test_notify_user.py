import asyncio

import pytest
from nio import RoomMessageText, SyncResponse

from delegate.loop import run_goal_loop


@pytest.mark.asyncio
async def test_notify_user(agent, alice, room_id, notify_user_tool, tmp_path):
    joke_file = tmp_path / "joke.md"

    # Establish alice's baseline sync token so we only see new messages from the bot
    initial_sync = await alice.sync(timeout=1000)
    assert isinstance(initial_sync, SyncResponse), initial_sync

    agent_task = asyncio.create_task(
        run_goal_loop(
            "Call write_file to save a joke about penguins in /joke.md. "
            "Then call notify_user once with the joke as the message. "
            "Then call IterationReport with notify_user=false.",
            agent,
            lambda: asyncio.to_thread(joke_file.exists),
            notify=notify_user_tool,
            sleep_fn=asyncio.sleep,
            max_iterations=5,
        )
    )

    try:
        # Wait for the loop (and its final notify_user_tool completion call) to finish
        agent_result = await asyncio.wait_for(agent_task, timeout=120)
        assert agent_result is True
        assert "penguin" in joke_file.read_text().casefold()

        # Drain all new Matrix messages sent during the run
        messages: list[RoomMessageText] = []
        async with asyncio.timeout(15):
            while len(messages) < 2:
                sync_response = await alice.sync(timeout=1000)
                assert isinstance(sync_response, SyncResponse), sync_response
                if room_id not in sync_response.rooms.join:
                    continue
                messages.extend(
                    event
                    for event in sync_response.rooms.join[room_id].timeline.events
                    if isinstance(event, RoomMessageText)
                    and event.sender != alice.user_id
                )

        bodies = [m.body.casefold() for m in messages]
        # 1. Agent shared the penguin joke via notify_user
        assert any("penguin" in b and "goal complete" not in b for b in bodies), bodies
        # 2. run_goal_loop sent its own completion notification
        assert any("goal complete" in b for b in bodies), bodies

    finally:
        if not agent_task.done():
            agent_task.cancel()
        await asyncio.gather(agent_task, return_exceptions=True)
