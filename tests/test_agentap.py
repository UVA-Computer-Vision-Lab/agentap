import base64
import hashlib
import json
import re
import sys
import zipfile

import pytest
from PIL import Image

from agentap import session, workspace
from agentap.agents import claude_code, codex
from agentap.harness.broker import PolicyError, Protocol

CANDIDATES = {"romav2": {"x": 101.5, "y": 52.25, "occluded": False, "visibility": 0.4},
              "alltracker": {"x": 98.0, "y": 50.0, "occluded": False, "visibility": 0.9}}


@pytest.fixture
def query(tmp_path):
    for name, color in (("ref.png", (200, 30, 30)), ("tgt.png", (30, 200, 30))):
        Image.new("RGB", (160, 120), color).save(tmp_path / name)
    return {"id": "src/clip/p0001/r00001/f00004", "reference_image": str(tmp_path / "ref.png"),
            "target_image": str(tmp_path / "tgt.png"), "reference_frame": 1, "target_frame": 4,
            "prompt": "Find A. Answer {\"targets\": [...]}"}


def unseal(sealed, target_bytes):
    data = base64.b64decode(sealed)
    key = hashlib.sha256(target_bytes).digest()
    stream = b"".join(hashlib.sha256(key + i.to_bytes(4, "big")).digest() for i in range(len(data) // 32 + 1))
    return json.loads(bytes(a ^ b for a, b in zip(data, stream)))


def stages_of(tool):
    return json.loads(re.search(r"^STAGES = (.*)$", tool, re.M).group(1))


def test_agentap_workspace_seals_the_candidates_and_has_three_stages(tmp_path, query):
    names, prompt, receipt = workspace.build(tmp_path / "work", query, query["prompt"], "codex", CANDIDATES)
    tool = (tmp_path / "work" / "zoom.py").read_text()
    assert names == ["reference.png", "target.png"]
    assert "You work in three stages" in prompt and "RoMa v2 (dense image matcher)" in prompt
    assert prompt.endswith(query["prompt"]) or query["prompt"] in prompt
    assert "101.5" not in tool                                  # the points are only in the sealed string
    stages = stages_of(tool)
    assert unseal(stages["sealed"], (tmp_path / "work" / "target.png").read_bytes()) == CANDIDATES
    assert (stages["coarse_views"], stages["refine_views"], stages["min_fraction"]) == (2, 5, 0.3333)
    assert receipt["zoom_sha256"] == hashlib.sha256(tool.encode()).hexdigest()
    assert receipt["candidates"] == CANDIDATES


def test_tools_workspace_has_two_stages_and_no_candidates(tmp_path, query):
    _, prompt, receipt = workspace.build(tmp_path / "work", query, query["prompt"], "claude_code")
    assert "You work in two stages" in prompt and "RoMa v2" not in prompt
    assert "structured output" in prompt                       # Claude Code answers through --json-schema
    assert "sealed" not in stages_of((tmp_path / "work" / "zoom.py").read_text())
    assert "candidates" not in receipt


def test_the_full_video_archive_holds_only_the_frames_between_the_two(tmp_path, query):
    clip = tmp_path / "clip.zip"
    with zipfile.ZipFile(clip, "w") as archive:
        for index in range(6):
            archive.writestr(f"f{index:05d}.jpg", f"frame {index}".encode())
    _, prompt, receipt = workspace.build(tmp_path / "work", query, query["prompt"], "codex", CANDIDATES, clip)
    with zipfile.ZipFile(tmp_path / "work" / workspace.ARCHIVE) as archive:
        assert archive.namelist() == ["frames/000000002.jpg", "frames/000000003.jpg"]
    assert "temporal_frames.zip" in prompt and "from the whole video" in prompt
    assert receipt["temporal"]["frames"] == 2
    assert stages_of((tmp_path / "work" / "zoom.py").read_text())["alltracker_video"] == 1


def test_the_codex_broker_refuses_server_tools_other_models_and_efforts():
    policy = {"models": {"gpt-6-astra"}, "effort": "high"}
    body = {"model": "gpt-6-astra", "input": [], "tools": [{"type": "function", "name": "exec_command"}],
            "reasoning": {"effort": "high"}, "client_metadata": {"x": 1}}
    data = codex.validate("/v1/responses", json.dumps(body).encode(), policy)
    assert data["store"] is False and data["stream"] is True and "client_metadata" not in data
    for change in ({"tools": [{"type": "web_search"}]}, {"model": "other"}, {"reasoning": {"effort": "low"}},
                   {"input": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}):
        with pytest.raises(PolicyError):
            codex.validate("/v1/responses", json.dumps({**body, **change}).encode(), policy)


def test_a_local_server_gets_developer_messages_folded_and_only_the_shell_tools():
    body = {"model": "m", "instructions": "base", "text": {"format": {}},
            "input": [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "dev"}]},
                      {"type": "message", "role": "user", "content": "hi"}],
            "tools": [{"type": "function", "name": "exec_command"}, {"type": "function", "name": "spawn_agent"}]}
    data = codex.validate_local("/v1/responses", json.dumps(body).encode())
    assert data["instructions"] == "base\n\ndev" and len(data["input"]) == 1 and "text" not in data
    assert [t["name"] for t in data["tools"]] == ["exec_command"]


def test_the_claude_broker_refuses_server_tools_and_sends_the_right_key_header(monkeypatch):
    with pytest.raises(PolicyError):
        claude_code.validate("/v1/messages", json.dumps({"model": "m", "messages": [],
                                                         "tools": [{"type": "web_search_20250305"}]}).encode())
    monkeypatch.setenv("TEST_KEY", "secret")
    anthropic = claude_code.MessagesProtocol("https://api.anthropic.com", "TEST_KEY")
    other = claude_code.MessagesProtocol("https://example.com/anthropic/api", "TEST_KEY")
    local = claude_code.MessagesProtocol("http://127.0.0.1:8033/v1", None)
    assert anthropic.auth_headers() == {"x-api-key": "secret"}
    assert other.auth_headers() == {"Authorization": "Bearer secret"} and local.auth_headers() == {}
    assert other.route("/v1/messages") == "/anthropic/api/v1/messages" and local.route("/v1/messages") == "/v1/messages"

    class Headers(dict):
        def get(self, key, default=None):
            return super().get(key, default)
    headers = Headers({"anthropic-beta": "claude-code-20250219", "x-api-key": "inert", "x-app": "cli"})
    assert anthropic.client_headers(headers)["anthropic-beta"] == "claude-code-20250219"
    assert "anthropic-beta" not in other.client_headers(headers)
    assert "x-api-key" not in anthropic.client_headers(headers)
    with pytest.raises(ValueError):
        claude_code.MessagesProtocol("http://example.com", None)       # plain http only to this host


def test_how_a_session_ended():
    quiet = {"errors": [], "produced": False}
    assert session.classify(quiet, {}, '{"targets": []}') == "answer"
    assert session.classify(quiet, {"last_status": "401"}, "") == "refused"
    assert session.classify(quiet, {"last_status": "429"}, "") == "rate_limit"
    assert session.classify({"errors": ["stream disconnected"], "produced": True}, {}, "") == "transient"
    assert session.classify(quiet, {"last_status": "200"}, "") == "never_reached"
    # out of time while the provider was answering: the session's own timeout, not an upstream failure
    assert session.classify({"errors": ["server error"], "produced": True}, {"last_status": "200"}, "", True) == "no_answer"


def test_codex_events_give_the_last_message_of_the_last_turn():
    lines = [json.dumps(e) for e in (
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "command_execution", "command": "/bin/bash -lc 'python3 zoom.py marks'",
                                            "exit_code": 0}},
        {"type": "item.completed", "item": {"type": "command_execution", "command": "ls", "exit_code": 0}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "{\"targets\": []}"}},
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 3, "reasoning_output_tokens": 1}})]
    summary = codex.CodexAgent({"model": "m"}).summarize(lines)
    assert summary["answer"] == "{\"targets\": []}" and summary["produced"]
    assert summary["commands"]["run"] == 2 and summary["commands"]["other"] == 1
    assert summary["usage"]["reasoning_tokens"] == 1


class StubProtocol(Protocol):
    def route(self, path):
        return None


class StubAgent(session.Agent):
    """An agent whose 'CLI' is a Python one-liner on the host: the session flow without a container. It takes Codex's
    prompt wording."""
    name = "codex"

    def __init__(self, config, reply):
        super().__init__(config)
        self.reply = reply

    def setup(self):
        return {"version": "1", "binary": {}}

    def protocol(self):
        return StubProtocol()

    def policy(self):
        return {"m"}, None

    def command(self, work, socket_dir, names, protected, check=False):
        out = '"image" "image"' if check else self.reply
        return [sys.executable, "-c", f"import sys; sys.stdin.read(); print({out!r})"]

    def summarize(self, lines):
        answer = next((json.loads(line)["answer"] for line in lines if line.startswith("{")), "")
        return {"usage": {"input_tokens": 5}, "errors": [], "commands": session.new_commands(),
                "produced": any(line.strip() for line in lines), "answer": answer}


def test_the_runner_answers_a_query_and_keeps_its_session(tmp_path, query):
    image = tmp_path / "image.sif"
    image.write_bytes(b"not a real image")
    reply = json.dumps({"answer": json.dumps({"targets": [{"id": query["id"], "x": 1, "y": 2, "occluded": False}]})})
    runner = session.Runner(StubAgent({"model": "m", "image": str(image)}, reply), tmp_path / "run", str(tmp_path))
    try:
        record = runner.ask(query, query["prompt"], CANDIDATES)
    finally:
        runner.close()
    assert json.loads(record["text"])["targets"][0]["x"] == 1
    assert record["sessions"][0]["outcome"] == "answer" and record["usage"] == {"input_tokens": 5}
    kept = tmp_path / "run" / record["sessions"][0]["folder"]
    assert (kept / "prompt.txt").read_text().startswith("You are a visual-correspondence agent")
    assert json.loads((kept / "session.json").read_text())["inputs"]["candidates"] == CANDIDATES
    assert json.loads((tmp_path / "run" / "harness.json").read_text())["files"]["agents/test_agentap.py"]


def test_the_runner_halts_after_three_queries_that_never_reach_the_model(tmp_path, query):
    image = tmp_path / "image.sif"
    image.write_bytes(b"x")
    runner = session.Runner(StubAgent({"model": "m", "image": str(image)}, ""), tmp_path / "run", str(tmp_path))
    try:
        for _ in range(2):
            assert runner.ask(query, query["prompt"])["error"] == "never_reached"
        with pytest.raises(session.Halt):
            runner.ask(query, query["prompt"])
    finally:
        runner.close()
