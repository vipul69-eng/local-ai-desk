# Local AI Desk — Engineering Notes

## Runtime

The React frontend uses Tauri IPC for native operations: `invoke` calls Rust commands, while Tauri events carry download progress, sidecar state, streamed response deltas, tool activity, and timer updates. Rust owns model files, the inference process, tool execution, and durable chat/task/note data.

At startup, the frontend requests `get_initial_state` and loads saved chat summaries. Rust resolves the model profile, checks that its files are present and verified, and reports download and server state. The default profile is embedded in the Rust application; remote manifest lookup is disabled (`REMOTE_MANIFEST_URL` is `None`).

## Model and inference lifecycle

The default profile downloads the Gemma 4 E2B Q4_0 GGUF file from Hugging Face. Model data is stored under Tauri's application-local data directory in `models/<model_id>`. Downloads stream into a `.part` file, resume with HTTP range requests, and can be paused without discarding progress. After download, Rust verifies the SHA-256 digest, renames the file into place, and writes a `.verified` stamp containing the expected digest and file size. If the stamp is missing or stale, startup re-hashes the file; for this model that means reading roughly 2.84 GB.

Once the model is verified, Tauri starts the external `llama-server` sidecar bound to `127.0.0.1`. It selects an available port starting at `38080`, passes the model path and context limit, and polls `/health` until the server is ready. A verified model is started automatically on app launch.

To release memory while idle, a background task checks every 20 seconds whether the sidecar has been inactive for more than three minutes. It will not unload while a chat/tool stream is active. When eligible, it kills the `llama-server` process and reports the `sleeping` state; the model files remain on disk, but the process's RAM/GPU allocations are released by the OS. The next chat or explicit reconnect starts the sidecar again and reloads the model, so the first response after an idle period can take longer.

The Tauri bundle expects a target-specific sidecar binary corresponding to `src-tauri/binaries/llama-server` (for example, `llama-server-aarch64-apple-darwin` on Apple Silicon macOS). A binary for another OS or architecture must be supplied before packaging for that target.

## Chat and tools

The frontend sends normalized conversation history and per-request settings to `send_chat_stream`. Rust forwards requests to the local server's OpenAI-compatible `/v1/chat/completions` endpoint and parses its server-sent event stream. Text deltas and tool-step status are emitted back to the frontend as Tauri events. History is normalized and bounded to the most recent 20 messages before inference.

The model receives Rust-defined tool schemas. Local tools cover date/time, arithmetic, unit conversion, recipe scaling, timers, tasks, and notes. When online tools are enabled, schemas also include web search, news, webpage reading, weather, currency conversion, and word definitions. An LLM-based search router may prefetch web results before the main response. Tool calls are executed in Rust, their results are added to the model conversation, and the model is asked to continue; tool execution is capped at four rounds per request. Retrieved research is held in bounded per-thread in-memory context and is separate from saved chat history.

Chat threads are stored as JSON files under the app-local data directory's `chats` folder. Writes use a temporary file followed by a rename. Tasks and notes are also persisted locally. The user's display name is kept in browser local storage; language, response style, and online-tool selection are currently frontend session state.

## Development

Install the locked JavaScript dependencies:

```sh
npm ci
```

Run the integrated desktop app in development mode:

```sh
npm run tauri -- dev
```

The Tauri CLI runs the configured Vite `beforeDevCommand` and connects the webview to `http://localhost:1420`. The Vite server uses a strict port, so stop any process already using 1420 before starting. Running `npm run dev` alone starts only the frontend; native Tauri commands and events require the desktop runtime.

For direct Rust iteration, start Vite in one terminal and run Tauri from another:

```sh
npm run dev
cd src-tauri
cargo run --no-default-features
```

`cargo run` does not invoke Tauri's `beforeDevCommand`; without Vite already running, the webview will not have the development frontend to load.

## Build and verification

Build and type-check the frontend:

```sh
npm run build
```

Check the Rust application from the Tauri crate:

```sh
cd src-tauri
cargo check --no-default-features
```

Create a distributable Tauri build from the repository root:

```sh
npm run tauri -- build
```

The Tauri build runs the configured frontend build before packaging. Packaging also requires the sidecar binary for the selected target.
