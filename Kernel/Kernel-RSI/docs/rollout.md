# Collect a seed-task rollout

The public seed package contains the task instructions and Docker build context.
This launcher uses Harbor 0.28.0 and Claude Code. The GPU service must already
be running with access to the matching evaluator. It provisions a fresh session
for each trial, while Harbor starts the session's stdio MCP process inside the
solver container. The solver receives its own session credential. Reference
implementations, verifier credentials, and hidden cases stay on the service.

## Start a GPU session

Use the evaluator's operator interface to provision a session for the selected
task and its original `instruction.md`. Save the following fields from the
response in a local file readable by the launcher. `prompt_sha` is the SHA-256
of the task's exact instruction bytes. A new session reports `preparing`.

```json
{
  "url": "https://gpu.example.org/sessions/example-session",
  "agent_token": "replace-with-the-task-scoped-token",
  "session_id": "example-session",
  "prompt_sha": "replace-with-the-instruction-sha256"
}
```

The session URL is the prefix for these authenticated JSON endpoints. Set it to
an address reachable from the controller and the Harbor Docker container. Use
HTTPS for a remote deployment. Keep the session file outside Git.

| Method and path relative to the session URL | Request | Response |
| --- | --- | --- |
| `GET /v1/session/context` | — | `session_id`, `candidate_filename` (`kernel.py`), `state`, and public budget information |
| `POST /v1/session/ready` | `{}` | Session context with state `running` |
| `POST /v1/session/verifications` | `source`, `invocation_key` | `verification_id`, `state`, `poll_after_seconds`, `resource_released` |
| `GET /v1/session/verifications/<id>` | — | Verification state and public feedback after GPU release |
| `POST /v1/session/submission` | `source`, `invocation_key` | `submitted` and `candidate_sha256` |

Each request uses `Authorization: Bearer <agent_token>`. The service owns GPU
scheduling, evaluator isolation, and replay of identical invocation keys. The
stdio bridge sends the bytes of `/workspace/solution/kernel.py` as UTF-8 source.
The service returns only feedback intended for the solver. The bridge does not
launch GPU workers or infer correctness from an accepted submission.

## Run Harbor

Install Harbor in a Python 3.12+ environment on a host with Docker. Provide your
model credentials through the Claude Code provider environment, for example
`ANTHROPIC_API_KEY`. The launcher creates a temporary task build context and
installs the MCP bridge as a small addition to the task's Dockerfile.

```bash
python -m pip install 'harbor==0.28.0'

python scripts/collect_rollouts.py \
  --task data/tasks/seed-tasks/A__aten__syn_1d57ba4a0d40502a6471 \
  --session-file /path/to/local/session.json \
  --output /path/to/new/rollout \
  --model anthropic/claude-sonnet-4-6
```

Add `--check` to validate the staged Harbor configuration and session binding
without starting a trial. Use a fresh session and output directory for each
attempt. The published task package supports collection with the GPU service's
MCP feedback. Harbor's final verifier is disabled because final scoring needs
the separately run evaluator and evaluation inputs. The complete local seed
evaluator, baselines and dev/heldout cases are now available in the
[evaluation supplement](evaluation.md). This supplies local scoring; it does
not automatically connect scoring to Harbor's session/verifier lifecycle.

Raw agent artifacts are under `OUTPUT/harbor/<trial>/agent/`, including
`trajectory.json` when Claude Code emits an ATIF trace. Harbor retains failed
trials too. Review and sanitize raw artifacts before distribution. The released
`seed-trajectory` JSONL files use a separate capture format.
