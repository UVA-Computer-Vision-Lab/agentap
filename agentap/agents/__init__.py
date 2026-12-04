"""The agent CLIs AgenTAP runs: Codex (OpenAI Responses endpoints) and Claude Code (Anthropic Messages endpoints)."""
from .claude_code import ClaudeCodeAgent
from .codex import CodexAgent

AGENTS = {"codex": CodexAgent, "claude_code": ClaudeCodeAgent}
