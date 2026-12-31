import asyncio

import pytest
from nio import (
    RoomMessageText,
    RoomSendResponse,
    SyncResponse,
)

from delegate.loop import run_goal_loop


@pytest.mark.asyncio
async def test_ask_user_messages_user(
    agent, notify_user_tool, alice, room_id, tmp_path
):
    joke_file = tmp_path / "joke.md"

    # Establish alice's baseline sync token so we only see new messages from the bot
    initial_sync = await alice.sync(timeout=1000)
    assert isinstance(initial_sync, SyncResponse), initial_sync

    agent_task = asyncio.create_task(
        run_goal_loop(
            "Call ask_user(question='What topic should the joke be about?') once. "
            "Use the returned answer to make up a joke about that topic. "
            "Call write_file to save the joke to /joke.md, "
            "then call IterationReport.",
            agent,
            lambda: asyncio.to_thread(joke_file.exists),
            notify=notify_user_tool,
            sleep_fn=asyncio.sleep,
            max_iterations=5,
        )
    )

    try:
        messages: list[RoomMessageText] = []
        async with asyncio.timeout(120):
            while not messages:
                if agent_task.done():
                    pytest.fail(
                        f"Agent completed without asking the user: {agent_task.result()}"
                    )
                sync_response = await alice.sync(timeout=1000)
                assert isinstance(sync_response, SyncResponse), sync_response
                if room_id not in sync_response.rooms.join:
                    continue
                messages = [
                    event
                    for event in sync_response.rooms.join[room_id].timeline.events
                    if isinstance(event, RoomMessageText)
                    and event.sender != alice.user_id
                ]

        assert len(messages) == 1, messages
        message = messages[0]
        assert message.body.strip(), message.body

        send_response = await alice.room_send(
            room_id=room_id,
            message_type="m.room.message",
            content={
                "msgtype": "m.text",
                "body": "Dogs.",
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": message.event_id,
                    "is_falling_back": True,
                    "m.in_reply_to": {"event_id": message.event_id},
                },
            },
        )
        assert isinstance(send_response, RoomSendResponse), send_response

        agent_result = await asyncio.wait_for(agent_task, timeout=120)
        assert agent_result is True
        joke_text = joke_file.read_text()
        assert "dog" in joke_text.casefold(), joke_text

    finally:
        if not agent_task.done():
            agent_task.cancel()
        await asyncio.gather(agent_task, return_exceptions=True)
