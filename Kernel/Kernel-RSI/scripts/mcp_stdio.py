"""Task-scoped KernelGenBench MCP bridge for a Harbor solver container."""

import json
import os
from pathlib import Path
import re
import stat
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


WORKSPACE = Path("/workspace/solution")
MAX_SOURCE_BYTES = 2_000_000
IDENTIFIER = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class SessionClient:
    def __init__(self, url, token):
        target = urlsplit(url)
        if (target.scheme not in {"https", "http"} or not target.hostname or target.username is not None
                or target.query or target.fragment):
            raise ValueError("Expected an HTTP(S) session URL without embedded credentials")
        if not token or not token.isascii() or any(c.isspace() for c in token):
            raise ValueError("Expected a task-scoped bearer token")
        self.url = url.rstrip("/") + "/v1/session/"
        self.token = token
        self.opener = build_opener(NoRedirect())

    def call(self, action, payload=None):
        request = Request(self.url + action,
                          data=None if payload is None else json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + self.token,
                                   "Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=30) as response:
                result = json.loads(response.read(MAX_SOURCE_BYTES + 1))
        except HTTPError as exc:
            exc.close()
            raise RuntimeError(f"GPU session returned HTTP {exc.code}") from None
        except (OSError, ValueError):
            raise RuntimeError(
                "GPU session unavailable or invalid response. For a lost response, "
                "retry with the same invocation key and unchanged file."
            ) from None
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object from the GPU session")
        return result


def read_candidate(code_path, root=WORKSPACE):
    if Path(code_path) not in {Path("kernel.py"), root / "kernel.py"}:
        raise ValueError("Save your candidate as /workspace/solution/kernel.py")
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open("kernel.py", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise ValueError("Expected a regular candidate file without hard links")
            with os.fdopen(fd, "rb", closefd=False) as handle:
                data = handle.read(MAX_SOURCE_BYTES + 1)
            after = os.fstat(fd)
            current = os.stat("kernel.py", dir_fd=directory, follow_symlinks=False)
            if (before.st_mtime_ns, before.st_ctime_ns) != (after.st_mtime_ns, after.st_ctime_ns) or (
                    after.st_dev, after.st_ino) != (current.st_dev, current.st_ino):
                raise ValueError("Candidate changed while reading. Retry after edits finish.")
        finally:
            os.close(fd)
    finally:
        os.close(directory)
    if len(data) > MAX_SOURCE_BYTES or not data.strip():
        raise ValueError("Candidate must contain between 1 and 2,000,000 bytes of UTF-8 source")
    return data.decode("utf-8")


def check_context(context, session_id, states):
    if (context.get("session_id") != session_id or context.get("state") not in states
            or context.get("candidate_filename") != "kernel.py"):
        raise ValueError("GPU session identity, state, or candidate filename does not match the rollout")


def main():
    from mcp.server.fastmcp import FastMCP

    try:
        backend = SessionClient(os.environ["KGB_SESSION_URL"], os.environ["KGB_SESSION_TOKEN"])
        session_id = os.environ["KGB_SESSION_ID"]
        check_context(backend.call("context"), session_id, {"preparing", "running"})
        check_context(backend.call("ready", {}), session_id, {"running"})
    except (KeyError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    mcp = FastMCP("KernelGenBench")

    def send(action, code_path, invocation_key):
        if not IDENTIFIER.fullmatch(invocation_key):
            raise ValueError("Invalid invocation key")
        try:
            source = read_candidate(code_path)
        except (OSError, UnicodeError):
            raise ValueError("Could not read kernel.py as a regular UTF-8 file") from None
        return backend.call(action, {"source": source, "invocation_key": invocation_key})

    @mcp.tool()
    def get_task_context() -> dict:
        """Read the current GPU session state and remaining time."""
        return backend.call("context")

    @mcp.tool()
    def verify_single(code_path: str, invocation_key: str) -> dict:
        """Enqueue a public GPU check for kernel.py and return its verification ID. Use a fresh key for a new test."""
        return send("verifications", code_path, invocation_key)

    @mcp.tool()
    def get_verification(verification_id: str) -> dict:
        """Read the GPU check status. Respect poll_after_seconds and wait for resource_released."""
        if not IDENTIFIER.fullmatch(verification_id):
            raise ValueError("Invalid verification ID")
        return backend.call("verifications/" + verification_id)

    @mcp.tool()
    def submit_kernel(code_path: str, invocation_key: str) -> dict:
        """Submit the final kernel.py. Reuse the key only if retrying the identical submission."""
        return send("submission", code_path, invocation_key)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
