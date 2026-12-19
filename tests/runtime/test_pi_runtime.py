"""Issue #2：PI（pi agent CLI）运行时引擎——参数/stdin/会话、NDJSON 解析、凭据通道、
descriptor/drift、探活与模型解析。能力范围与 DSH 对齐。
"""
import json
import os
import stat
import subprocess
import sys

import pytest

from src.domains.runtime.engine.pi import PiRuntime
from src.domains.runtime.engine.base import AgentRuntime


@pytest.fixture
def runtime():
    return PiRuntime()


# ── 参数构建：prompt 走 stdin，session_id 透传 ────────────────────────────────

def test_build_args_prompt_via_stdin(runtime):
    args = runtime.build_args("多行\n提示词", "")
    assert args[:2] == ["--mode", "json"]
    assert args[-1] == "-"           # 末尾 "-" 是 stdin 读取标记
    assert "多行\n提示词" not in args  # prompt 不进 argv（规避 cmd 壳多行截断）
    assert "--session" not in args


def test_build_args_session_passthrough(runtime):
    args = runtime.build_args("hi", "sess-123")
    assert args[-3:] == ["--session", "sess-123"]


def test_build_args_no_prompt_has_no_stdin_marker(runtime):
    args = runtime.build_args("", "sess-9")
    assert args == ["--mode", "json", "--session", "sess-9"]


def test_is_agent_runtime(runtime):
    assert isinstance(runtime, AgentRuntime)
    assert runtime.name == "pi" and runtime.binary == "pi"
    assert runtime.prompt_via_stdin is True


# ── NDJSON 解析：统一事件映射 ────────────────────────────────────────────────

@pytest.mark.parametrize("line", ["", "   ", "not json", "[]", "null", "42"])
def test_parse_output_noise_returns_none(runtime, line):
    assert runtime.parse_output(line) is None


def test_parse_output_unified_events(runtime):
    def p(**event):
        return runtime.parse_output(json.dumps(event))

    assert p(type="session", sessionId="s1") == {"type": "step_start", "sessionID": "s1"}
    assert p(type="step_start", sessionID="s2") == {"type": "step_start", "sessionID": "s2"}

    assert p(type="text", text="你好") == {"type": "text", "text": "你好", "sessionID": ""}
    assert p(type="text", text="") is None

    assert p(type="reasoning", text="思考") == {"type": "reasoning", "text": "思考"}
    assert p(type="thinking", text="思") == {"type": "reasoning", "text": "思"}

    assert p(type="tool_call", tool="read", input={"path": "a"}) == \
        {"type": "tool_use", "tool": "read", "input": {"path": "a"}, "sessionID": ""}
    # 非 dict input 包一层 raw，避免消费端按 dict 取键报错
    assert p(type="tool_use", name="grep", input="partial") == \
        {"type": "tool_use", "tool": "grep", "input": {"raw": "partial"}, "sessionID": ""}

    assert p(type="tool_result", result="ok")["text"] == "ok"
    assert p(type="tool_result", result="boom", status="error")["text"] == "Error: boom"

    assert p(type="final") == {"type": "other", "raw": "final"}


def test_parse_output_step_finish_snake_and_camel(runtime):
    snake = runtime.parse_output(json.dumps({
        "type": "usage", "usage": {"input": 10, "output": 5, "reasoning": 2, "cache_read": 3}}))
    assert snake["type"] == "step_finish"
    assert snake["tokens"] == 15
    assert snake["usage"] == {"input": 10, "output": 5, "reasoning": 2, "cache_read": 3}

    camel = runtime.parse_output(json.dumps({
        "type": "step_finish",
        "usage": {"inputTokens": 7, "outputTokens": 3, "totalTokens": 10,
                  "cacheReadTokens": 1}}))
    assert camel["tokens"] == 10
    assert camel["usage"]["input"] == 7 and camel["usage"]["cache_read"] == 1


def test_parse_output_status_and_errors(runtime):
    step_end = runtime.parse_output(json.dumps(
        {"type": "status", "phase": "step_end", "usage": {"input": 4, "output": 1}}))
    assert step_end["type"] == "step_finish" and step_end["tokens"] == 5

    turn_err = runtime.parse_output(json.dumps({
        "type": "status", "phase": "turn_end",
        "reason": {"kind": "error", "error": {"message": "no creds", "code": "MISSING_CREDENTIAL"}}}))
    assert turn_err == {"type": "error", "message": "no creds", "code": "MISSING_CREDENTIAL"}

    turn_ok = runtime.parse_output(json.dumps({"type": "status", "phase": "turn_end", "reason": {}}))
    assert turn_ok["type"] == "other"

    framework_err = runtime.parse_output(json.dumps(
        {"type": "error", "error": {"message": "boom", "code": "E1"}}))
    assert framework_err == {"type": "error", "message": "boom", "code": "E1"}


def test_parse_output_unknown_event(runtime):
    assert runtime.parse_output(json.dumps({"type": "mystery"})) == \
        {"type": "other", "raw": "mystery"}


# ── 端到端：真实子进程 + stdin + NDJSON ──────────────────────────────────────

def test_end_to_end_stdin_and_stream(runtime, tmp_path):
    script = tmp_path / "fake_pi.py"
    script.write_text(
        "import json, sys\n"
        "prompt = sys.stdin.read()\n"
        "def emit(**e):\n"
        "    print(json.dumps(e), flush=True)\n"
        "emit(type='session', sessionId='sess-1')\n"
        "emit(type='text', text=prompt)\n"
        "emit(type='reasoning', text='思考')\n"
        "emit(type='tool_call', tool='read', input={'path': 'a.txt'})\n"
        "emit(type='tool_result', result='ok', status='ok')\n"
        "emit(type='status', phase='step_end', usage={'input': 10, 'output': 5, 'cache_read': 2})\n"
        "emit(type='final')\n",
        encoding="utf-8")

    prompt = "第一行\n第二行\n"
    args = [sys.executable, str(script)] + runtime.build_args(prompt, "sess-1")
    proc = subprocess.run(args, input=prompt.encode("utf-8"),
                          capture_output=True, timeout=30)
    assert proc.returncode == 0, proc.stderr

    events = [runtime.parse_output(line)
              for line in proc.stdout.decode("utf-8").splitlines()]
    events = [e for e in events if e]
    types = [e["type"] for e in events]
    assert types == ["step_start", "text", "reasoning", "tool_use",
                     "tool_result", "step_finish", "other"]
    # 会话来自 session 事件
    assert events[0]["sessionID"] == "sess-1"
    # prompt 经 stdin 原样到达子进程（多行不被截断）
    assert events[1]["text"] == prompt
    assert events[3]["tool"] == "read" and events[3]["input"] == {"path": "a.txt"}
    assert events[5]["tokens"] == 15
    assert events[5]["usage"] == {"input": 10, "output": 5, "reasoning": 0, "cache_read": 2}


# ── 凭据通道：prepare_env、0600、用后清理、git exclude 登记 ───────────────────

def test_prepare_env_writes_0600_auth_file(runtime, tmp_path):
    env = {"GRAPE_SESSION_TOKEN": "tk_pi_secret"}
    path = runtime.prepare_env(env, cwd=str(tmp_path))
    assert path and env["GRAPE_AUTH_FILE"] == path
    assert os.path.isfile(path)
    assert os.stat(path).st_mode & 0o077 == 0     # 仅属主可读写（0600）
    assert open(path, encoding="utf-8").read() == "tk_pi_secret"
    # 用后清理由 executor 负责，这里验证删除后不残留
    os.unlink(path)
    assert not os.path.exists(path)


def test_prepare_env_no_token_returns_none(runtime, tmp_path):
    env = {}
    assert runtime.prepare_env(env, cwd=str(tmp_path)) is None
    assert "GRAPE_AUTH_FILE" not in env


def test_prepare_env_registers_git_exclude(runtime, tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, timeout=30)
    env = {"GRAPE_SESSION_TOKEN": "tk_pi"}
    path = runtime.prepare_env(env, cwd=str(tmp_path))
    assert path
    exclude = (tmp_path / ".git" / "info" / "exclude").read_text(encoding="utf-8")
    assert ".grape-sess-*.tok" in exclude


def test_prepare_env_empty_cwd_fallback_tmp(runtime):
    env = {"GRAPE_SESSION_TOKEN": "tk_tmp_pi"}
    path = runtime.prepare_env(env, cwd="")
    try:
        assert path and env["GRAPE_AUTH_FILE"] == path
        assert os.stat(path).st_mode & 0o077 == 0
        assert open(path, encoding="utf-8").read() == "tk_tmp_pi"
    finally:
        if path and os.path.exists(path):
            os.unlink(path)


def test_prepare_env_failure_cleans_up(runtime, tmp_path, monkeypatch):
    real_open = os.open

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "open", boom)
    env = {"GRAPE_SESSION_TOKEN": "tk_pi"}
    assert runtime.prepare_env(env, cwd=str(tmp_path)) is None
    assert "GRAPE_AUTH_FILE" not in env
    # 恢复后目录里不应残留半成品文件
    monkeypatch.setattr(os, "open", real_open)
    leftovers = [n for n in os.listdir(tmp_path) if n.startswith(".grape-sess-")]
    assert leftovers == []


# ── 能力位：scrub 引擎必须自报文件通道（注册表守卫口径） ────────────────────────

def test_capability_flags_align_with_dsh(runtime):
    assert runtime.scrubs_parent_env is True
    assert runtime.auth_file_channel is True


# ── 注册 / 发现 / 探活 ───────────────────────────────────────────────────────

def test_registered_backend_is_pi_runtime():
    from src.domains.runtime.agents.executor import get_backend
    backend = get_backend("pi")
    assert isinstance(backend, PiRuntime)


def test_discover_includes_pi_when_installed(monkeypatch):
    from src.domains.runtime.engine import os_adapter
    from src.domains.runtime.agents.executor import discover_backends
    monkeypatch.setattr(os_adapter, "find_cli_candidates",
                        lambda cli: ["/fake/pi"] if cli == "pi" else [])
    found = {e["name"]: e for e in discover_backends()}
    assert "pi" in found
    assert found["pi"]["installed"] is True
    assert found["pi"]["cli_path"] == "/fake/pi"
    assert found["pi"]["cli"] == "pi"


def test_descriptor_present_and_valid():
    from src.domains.runtime.engine.descriptor import get_registry
    reg = get_registry()
    assert reg.invalid == {}
    d = reg.get("pi")
    assert d is not None and d["canonical"] == "pi"
    assert d["protocol"] == "ndjson"
    assert d["discover"]["cli"] == "pi"
    assert d["probe"]["mode"] == "cli_run"
    assert d["capabilities"]["sandbox_installable"] is False


def test_drift_zero_with_pi():
    from scripts.engine_descriptor_drift import collect_drift
    assert collect_drift() == []


def test_probe_deep_ok(monkeypatch):
    from types import SimpleNamespace
    from src.domains.runtime.engine import probe_dispatch
    monkeypatch.setattr(probe_dispatch.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0, stdout="pi 1.0\n", stderr=""))
    result = probe_dispatch.probe_deep("pi", "/fake/pi")
    assert result["status"] == "ok"


# ── 模型解析：PI_HOME/config.json ────────────────────────────────────────────

def test_detect_engine_model_from_pi_home(tmp_path, monkeypatch):
    from src.domains.runtime.engine import engine_model
    home = tmp_path / ".pi"
    home.mkdir()
    (home / "config.json").write_text(
        json.dumps({"model": "glm-pi-5.3", "apiKey": "sk-should-not-leak"}),
        encoding="utf-8")
    monkeypatch.setenv("PI_HOME", str(home))
    engine_model._model_cache.clear()
    got = engine_model.detect_engine_model("pi")
    assert got == "glm-pi-5.3"
    assert "sk-" not in got  # 密钥不进入模型名返回值


def test_detect_engine_model_pi_missing_returns_empty(tmp_path, monkeypatch):
    from src.domains.runtime.engine import engine_model
    monkeypatch.setenv("PI_HOME", str(tmp_path / "empty"))
    engine_model._model_cache.clear()
    assert engine_model.detect_engine_model("pi") == ""
