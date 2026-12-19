"""PI（pi agent CLI）运行时引擎——能力范围与 DSH 对齐（Issue #2）。

与 DSH 同族：headless JSON 流（NDJSON）、prompt 经 stdin 传入、会 scrub 父进程 env
里的 token、凭据只经 GRAPE_AUTH_FILE 文件通道到达子进程。

PI 的 CLI 参数与输出流以实机捕获为准（本环境未安装 pi 二进制，故 build_args 与
parse_output 采用如下已登记契约；接入真机后只需按实际 `pi --help` 与真实 NDJSON 微调）：

- 调用形态：``pi --mode json [--session <id>] -``（``-`` = 从 stdin 读多行 prompt）；
- 输出流：每行一个 JSON 对象，``type`` 标注事件种类，映射到统一事件
  ``step_start / text / reasoning / tool_use / tool_result / step_finish / error``。
"""
import json
import logging
import os
import secrets
import subprocess
import tempfile

from .base import AgentRuntime

log = logging.getLogger(__name__)


class PiRuntime(AgentRuntime):
    name = "pi"
    binary = "pi"
    # prompt 经 stdin 传入（`pi run ... -` 从 stdin 读任务），规避 Windows cmd 壳把
    # argv 中的换行当作命令分隔符截断多行提示词（同 DSH / Codex / issue #351 口径）。
    prompt_via_stdin = True
    # PI 子进程 scrub 掉 env 里的 token，凭据只能经 GRAPE_AUTH_FILE 到达；
    # executor 以此为判据，在 prepare_env 落盘成功后发布 GRAPE_AUTH_READY。
    # scrubs_parent_env 是能力位契约：会 scrub 的引擎必须自报 auth_file_channel，
    # 由 tests/runtime/test_issue_6562_auth_ready.py 的注册表守卫静态钉住。
    scrubs_parent_env = True
    auth_file_channel = True

    def build_args(self, prompt: str, session_id: str = "") -> list[str]:
        args = ["--mode", "json"]
        if session_id:
            args += ["--session", session_id]
        return args

    def parse_output(self, line: str) -> dict | None:
        if not line or not line.strip():
            return None
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(event, dict):
            return None

        et = event.get("type", "")

        # 会话建立 → step_start（携带 sessionID 供会话续接）
        if et == "message_update":
            delta = event.get("assistantMessageEvent") or {}
            kind = {"text_delta": "text", "thinking_delta": "reasoning"}.get(delta.get("type"))
            if kind and delta.get("delta"):
                return {"type": kind, "text": str(delta["delta"]), "sessionID": ""}
            return None

        if et == "message_end":
            msg = event.get("message") or {}
            if msg.get("role") == "assistant" and msg.get("usage"):
                return self._step_finish(msg["usage"])
            return None

        if et == "agent_end" and not event.get("willRetry"):
            messages = event.get("messages") or []
            msg = next((m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "assistant"), {})
            if msg.get("stopReason") in ("error", "aborted"):
                return {"type": "error", "message": str(msg.get("errorMessage") or msg["stopReason"])}

        if et == "agent_settled":
            if event.get("aborted"):
                return {"type": "error", "message": "Pi run aborted", "terminal": True}
            return {"type": "other", "raw": et, "terminal": True}

        if et in ("session", "step_start"):
            sid = (event.get("sessionID") or event.get("sessionId")
                   or event.get("session_id") or event.get("id") or "")
            return {"type": "step_start", "sessionID": str(sid)}

        if et == "status":
            phase = event.get("phase", "")
            if phase == "step_end":
                return self._step_finish(event.get("usage"))
            if phase == "turn_end":
                reason = event.get("reason") or {}
                if isinstance(reason, dict) and reason.get("kind") == "error":
                    err = reason.get("error") or {}
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    out = {"type": "error", "message": msg or str(reason)}
                    if isinstance(err, dict) and err.get("code"):
                        out["code"] = err["code"]
                    return out
                return {"type": "other", "raw": f"status:{phase}"}
            return {"type": "other", "raw": f"status:{phase or 'unknown'}"}

        if et in ("thinking", "reasoning"):
            text = event.get("text", "")
            return {"type": "reasoning", "text": str(text)} if text else None

        if et == "text":
            text = event.get("text", "")
            return {"type": "text", "text": str(text), "sessionID": ""} if text else None

        if et in ("tool_call", "tool_use"):
            inp = event.get("input")
            if not isinstance(inp, dict):
                # emitter 约定：input 解析失败时保留原始字符串 → 包一层，避免消费端按 dict 取键报错
                inp = {"raw": inp} if inp is not None else {}
            return {"type": "tool_use", "tool": event.get("tool") or event.get("name", ""),
                    "input": inp, "sessionID": ""}

        if et == "tool_result":
            result = event.get("result", event.get("content", ""))
            if not isinstance(result, str):
                result = json.dumps(result, ensure_ascii=False) if result is not None else ""
            status = event.get("status", "")
            text = result if status != "error" else f"Error: {result}"
            return {"type": "tool_result", "text": text, "sessionID": ""}

        # final：与最后一个 text 事件内容重复（实测两者皆为最终答案）→ 不再作为 text 投喂
        if et == "final":
            return {"type": "other", "raw": "final"}

        if et in ("usage", "step_finish") and et != "error":
            return self._step_finish(event.get("usage") or event)

        if et == "error":
            err = event.get("error")
            if isinstance(err, dict):
                msg = err.get("message") or json.dumps(err, ensure_ascii=False)
                out = {"type": "error", "message": str(msg)}
                if err.get("code"):
                    out["code"] = err["code"]
                return out
            return {"type": "error", "message": str(event.get("message") or event)}

        return {"type": "other", "raw": et or "unknown"}

    @staticmethod
    def _step_finish(usage: object) -> dict:
        if not isinstance(usage, dict):
            return {"type": "step_finish", "tokens": 0}

        def _n(*keys: str) -> int:
            for key in keys:
                if key in usage:
                    try:
                        return int(usage.get(key) or 0)
                    except (TypeError, ValueError):
                        return 0
            return 0

        input_tokens = _n("input", "inputTokens")
        output_tokens = _n("output", "outputTokens")
        total = _n("total", "totalTokens")
        if not total:
            total = input_tokens + output_tokens
        return {
            "type": "step_finish",
            "tokens": total,
            "usage": {
                "input": input_tokens,
                "output": output_tokens,
                "reasoning": _n("reasoning", "reasoningTokens"),
                "cache_read": _n("cache_read", "cacheReadTokens"),
            },
        }

    def get_env(self, account: str = "", user_id: int = 0) -> dict:
        env = os.environ.copy()
        from src.kernel.config import SKILLS_DIR
        env["DEVOPS_SKILLS_DIR"] = SKILLS_DIR
        return env

    def prepare_env(self, env: dict, cwd: str = "") -> "str | None":
        sess_tok = env.get("GRAPE_SESSION_TOKEN", "")
        if not sess_tok:
            return None
        auth_path = None
        auth_file_created = False
        try:
            if cwd:
                os.makedirs(cwd, exist_ok=True)
                # .git/info/exclude 注册复用 task_env_file 的单一实现，别在引擎里内联一份；
                # 否则下次新增敏感临时文件会漏改一处。
                try:
                    from src.domains.runtime.engine.task_env_file import register_git_exclude
                    if not register_git_exclude(cwd, [".grape-sess-*.tok"]):
                        log.warning(
                            "prepare_env: .git/info/exclude not registered for cwd=%s "
                            "(token residue risk on crash)", cwd)
                except Exception as _exc:
                    log.warning(
                        "prepare_env: failed to register .git/info/exclude for cwd=%s: %s "
                        "(token residue risk on crash)", cwd, _exc)

                auth_path = os.path.join(cwd, f".grape-sess-{secrets.token_hex(4)}.tok")
                fd = os.open(auth_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                auth_file_created = True
                try:
                    os.write(fd, sess_tok.encode("utf-8"))
                finally:
                    os.close(fd)
            else:
                log.warning(
                    "prepare_env: cwd is empty; falling back to host temp file "
                    "(may be invisible inside bwrap sandbox)")
                fd, auth_path = tempfile.mkstemp(prefix=".grape-sess-", suffix=".tok")
                auth_file_created = True
                try:
                    os.write(fd, sess_tok.encode("utf-8"))
                finally:
                    os.close(fd)
                os.chmod(auth_path, 0o600)
            env["GRAPE_AUTH_FILE"] = auth_path
            return auth_path
        except Exception as _exc:
            if auth_file_created and auth_path:
                try:
                    os.unlink(auth_path)
                except OSError:
                    pass
            log.warning("prepare_env: failed to create token file for cwd=%s: %s "
                        "(fallback to env token)", cwd or "<empty>", _exc)
            return None
