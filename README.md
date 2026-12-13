# Linux Command Copilot

A local Ubuntu Streamlit chat app that uses **real Responses API function calling**
with OpenAI/Azure OpenAI to request execution of Linux commands. The user must
approve the exact command before it is run. Other providers retain the original
structured-JSON proposal workflow (not function calling).

## Run

From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1
```

Open http://localhost:8501. If venv is unavailable, install Ubuntu's python3-venv
package. Keep the app local; it has no multiuser authentication or execution sandbox.

## Model settings on the left

Choose a provider, then enter its API key and model ID. The model must be
available in your account and support the API features used by the adapter.

| Provider | Required settings | Integration |
| --- | --- | --- |
| OpenAI | API key, model ID | Responses API function calling |
| Google Gemini | Gemini API key, model ID | Google GenAI generate_content with JSON schema |
| Anthropic Claude | Anthropic API key, model ID | Messages with structured outputs |
| Azure OpenAI | API key, deployment name, resource endpoint | Azure v1 Responses API function calling |
| OpenAI-compatible | API base URL, model ID, key if required | Chat Completions, locally validated JSON |

OpenAI-compatible can connect to a compatible local model server. Use its API
base URL including /v1 where required, e.g. http://localhost:11434/v1. Only
localhost HTTP endpoints are accepted; remote connections require HTTPS.
Compatibility is not universal: servers must support the request shape, and the
model must return the requested JSON. Malformed or refused responses cannot
create an executable proposal. This is not a guarantee for literally every LLM.

Keys are masked, held in server-side session memory, and not saved to disk or chat.
Changing providers clears credentials, conversation and pending approval so a
previous provider's data is not automatically sent elsewhere. This version uses
sidebar settings, not .env defaults. API usage may incur provider charges.

## ECE553 real tool-calling workflow (OpenAI / Azure OpenAI)

1. The user types a natural-language task in Live model mode.
2. `llm.request_command_tool()` sends a Responses API request with a strict
   `execute_linux_command` tool definition, `tool_choice='auto'`, and
   `store=False`.
3. The model returns a **real `function_call`** with `name`, JSON `arguments`,
   and `call_id` (or ordinary text for questions). The app validates the
   arguments and keeps the model's response items in session state.
4. The user reviews the exact command and clicks **Approve and execute**, or
   **Reject / revise**. A conversational "yes" is not approval.
5. On approval, `executor.dispatch_tool('execute_linux_command', ...)` calls
   the existing `executor.execute()` Bash subprocess implementation. On rejection,
   nothing runs.
6. `llm.finish_command_tool()` sends `function_call_output` linked to the
   original `call_id`, plus the preserved response items, to the model. The
   model then writes a grounded final explanation. Additional function calls
   are disabled in this completion step.
7. The interface has an **Actual Responses API tool-call trace** expansion so
   you can demonstrate the protocol during the final presentation.

`store=False` means that the app must replay the original model output items,
including any encrypted reasoning items, on the completion call. The code does
not rely on `previous_response_id`. Only one tool request per chat turn is
supported; multiple calls are rejected without executing any command.

**Privacy and security:** The command executes on the machine running Streamlit,
with that user's OS permissions; **this is not a sandbox**. Run the application
only on a disposable Ubuntu VM/container or dedicated restricted user account.
Review generated commands carefully: syntax validation and simple risk patterns
cannot establish safety. The `function_call_output` follow-up sends up to 4,000
characters of output to the selected provider, so do not approve commands that
could reveal confidential files, tokens, or credentials. For a production system,
add OS-level isolation and stronger command policy controls. Tool calling is not
remote execution by the LLM: your Python process remains responsible for it.

## Who asks permission?

The model generates a contextual permission question along with its command.
The application controls the approval buttons and the actual execution permission.
A generated question is conversational text, not an enforcement mechanism.
Only clicking **Approve and execute** consumes the pending proposal and runs that
exact command once. A typed yes, model-provided approval, or generated instruction
to skip confirmation cannot trigger execution. If a permission question is empty,
the UI supplies a fixed fallback question. Demo questions are fixed examples.

## Chat, review, approve

1. Describe a task in chat. The assistant can ask clarification questions.
2. Review the proposed command, explanation, risk, and working directory.
3. Click **Approve and execute** if satisfied. Typing "yes" is not execution approval.
4. Or click **Reject / revise**, then describe the correction in chat.
5. See output and the exit code. Execution never retries automatically.

Each approval is consumed before execution. New chat requests, a rejection, or
changes to execution settings invalidate pending approval. Syntax is checked by
Bash before running. Risk patterns and model labels are advisory, not proof of safety.
Commands run with your account's permissions and can change or delete accessible
files. This is not a sandbox. Do not approve commands you do not understand.

Choose **Demo** for fixed examples without API calls. Demo commands also require
approval. Choose **Live model** for normal conversation.

## Terminal options

- **Ubuntu desktop terminal** (default): opens Ptyxis, GNOME Terminal, xterm or x-terminal-emulator on the same
  Ubuntu desktop that runs Streamlit. Shows the command and its output, then waits
  for Enter before closing. Output also appears in chat. A graphical session and
  one of these terminal programs are required. The app never silently falls back
  to another execution mode if terminal launch fails.
- **Bash with output in this app**: runs Bash locally and shows results inside
  Streamlit without opening a separate window. Useful on headless systems.

Commands receive no interactive input. Sudo/password prompts, interactive tools,
long-running services and persistent shell sessions are outside this version's
scope. Select the working directory explicitly; `cd` does not persist between runs.
The timeout is 5–120 seconds. Output is capped at 64 KiB. A timeout kills the
command process group but cannot undo side effects. Process-group cleanup is not
containment against deliberately detached processes.

Only a limited environment is passed to commands, excluding app/API variables.
Commands still have the user's ordinary filesystem permissions, including access
to readable configuration files. Closing the browser is not a cancellation control;
use the short timeout. Exit code 0 alone does not verify task completion.

Requests and recent chat go to the selected provider. In the OpenAI/Azure tool-calling path, up to 4,000 characters of terminal output
are sent automatically to the selected provider after you approve execution.
For other providers, output remains local unless you click **Ask model about result**.
Provider API usage may incur charges.

## Validation

```bash
python -m unittest discover -s tests -v
```

Tests cover approval, rejection, preventing repeat execution on rerun, setting
changes, missing credentials, output capture, syntax rejection, output limits,
secret environment filtering and timeouts. Provider adapter tests use mocked API
responses; use the opt-in live tests below to verify real calls with your
credentials. Desktop launch needs a local Ubuntu GUI check; this build
was tested on a headless Linux host.

### Live provider tests (opt-in)

`tests/test_live_providers.py` calls the real provider APIs through the same
adapters the app uses. Every test is **skipped** unless `LIVE_LLM_TESTS=1` is set
and that provider's variables are present, so the normal command above never
makes network calls. Generated commands are **never executed**: the tool-calling
round trip returns a synthetic result to the model with the real `call_id`.
Live calls use your keys and may incur small provider charges.

| Provider | Variables | What is checked |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY`, `OPENAI_MODEL` | `ask_model` structured reply; tool call + `function_call_output` round trip; bad key gives the auth message with the key redacted |
| Anthropic Claude | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | `ask_model` structured reply, with assistant-first history |
| Google Gemini | `GEMINI_API_KEY`, `GEMINI_MODEL` | `ask_model` structured reply; `list_gemini_models` (key only) and that the model is listed |
| Azure OpenAI | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `ask_model` structured reply; tool-calling round trip |
| OpenAI-compatible | `OPENAI_COMPATIBLE_BASE_URL`, `OPENAI_COMPATIBLE_MODEL`, optional `OPENAI_COMPATIBLE_API_KEY` | `ask_model` with locally validated JSON |

Use model IDs that your account can access and that support the features in the
table above. Set only the providers you want to check; the rest are skipped.

```bash
export LIVE_LLM_TESTS=1
export OPENAI_API_KEY=...        OPENAI_MODEL=...
export ANTHROPIC_API_KEY=...     ANTHROPIC_MODEL=...
export GEMINI_API_KEY=...        GEMINI_MODEL=...
# Local server example (e.g. Ollama):
export OPENAI_COMPATIBLE_BASE_URL=http://localhost:11434/v1 OPENAI_COMPATIBLE_MODEL=llama3.2
python -m unittest tests.test_live_providers -v
```

Prefix the command with a leading space or use a shell that keeps secrets out
of history if you paste keys inline. Failures print the app's own diagnostic
from `describe_error()`, with keys redacted.

## Files

- `app.py`: Streamlit UI, chat state, approval and result flow.
- `llm.py`: provider adapters, structured responses, tool-call schema, model function calls and tool-result follow-up.
- `executor.py`: approved tool-call dispatcher, Bash validation, bounded execution, and desktop terminal runner.
- `.streamlit/config.toml`: local-only server default and theme.
- `tests/test_app.py`: execution and UI checks.
- `tests/test_tool_calling.py`: mock Responses API tests for function_call / function_call_output.
- `tests/test_providers.py`: mock tests for each provider adapter.
- `tests/test_live_providers.py`: opt-in live API tests, skipped without `LIVE_LLM_TESTS=1` and keys.

References:
- https://docs.streamlit.io/develop/api-reference/chat
- https://developers.openai.com/api/reference/python
- https://docs.python.org/3/library/subprocess.html

Additional references:
- https://googleapis.github.io/python-genai/
- https://platform.claude.com/docs/en/build-with-claude/structured-outputs
- https://code.visualstudio.com/docs/agents/run/approvals
