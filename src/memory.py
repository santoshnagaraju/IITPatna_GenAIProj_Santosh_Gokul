"""Windowed conversation memory built on LangChain's InMemoryChatMessageHistory."""
from __future__ import annotations

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage

from src.config import settings


class ConversationMemory:
    def __init__(self, max_turns: int | None = None):
        self.max_turns = max_turns or settings.memory_turns
        self._history = InMemoryChatMessageHistory()

    def add_turn(self, user: str, assistant: str) -> None:
        self._history.add_user_message(user)
        self._history.add_ai_message(assistant)

    @property
    def messages(self) -> list[BaseMessage]:
        """Only the last ``max_turns`` user/assistant pairs (keeps the prompt small)."""
        return self._history.messages[-2 * self.max_turns :]

    def as_text(self) -> str:
        return "\n".join(f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}" for m in self.messages)

    def last_user_question(self) -> str | None:
        for m in reversed(self.messages):
            if m.type == "human":
                return str(m.content)
        return None

    def clear(self) -> None:
        self._history.clear()

    def __len__(self) -> int:
        return len(self._history.messages)
