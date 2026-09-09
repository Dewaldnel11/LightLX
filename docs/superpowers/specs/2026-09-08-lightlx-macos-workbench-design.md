# LightLX macOS Workbench Design

Date: 2026-09-08  
Status: Approved for implementation planning

## Product decision

LightLX becomes a self-contained native macOS application for Apple Silicon. The app replaces the terminal interface once the packaged release passes the acceptance journeys in this specification.

The product uses a Workbench layout: persistent navigation on the left, chat and agent work in the center, and an optional activity inspector on the right. It uses a distinctive editorial visual identity rather than a generic AI-chat aesthetic.

## Goals

- Make installing, configuring, and running LightLX understandable without a terminal.
- Preserve the existing MLX inference engines, agent loop, tools, sessions, memory, brain, MCP, and remote providers.
- Treat local MLX, Hugging Face, Ollama, LM Studio, and custom OpenAI-compatible servers as first-class model sources.
- Restore the last workspace and conversation at launch.
- Expose model state, context use, downloads, tools, and failures without overwhelming the chat.
- Provide per-workspace Ask and Auto trust modes.
- Ship a signed, notarized, self-contained `.app`; keep model weights outside the bundle.
- Recover cleanly from cancellation, backend crashes, interrupted downloads, and incompatible models.

## Non-goals

- Rewriting MLX inference or the agent engine in Swift.
- Supporting Intel Macs, iOS, iPadOS, Windows, or Linux in the first desktop release.
- Running multiple local MLX models concurrently.
- Building a general-purpose code editor or terminal emulator.
- Syncing sessions or models through a cloud account.
- Sandboxing model weights inside the application bundle.

## Experience architecture

### Launch and restoration

On launch, LightLX restores:

- the last workspace;
- the selected model connection;
- the active conversation;
- left and right sidebar visibility and widths;
- the workspace trust mode;
- unfinished downloads and recoverable agent turns.

Restoration never blocks the window from opening. The Workbench appears immediately in a loading state while the Python worker starts. If restoration fails, the center surface becomes a Recovery view with the preserved session, error summary, and actions to restart the worker, choose another model, or open the model library.

First launch runs a guided readiness check:

1. Confirm Apple Silicon and the supported macOS version.
2. Verify the bundled Python runtime and MLX imports.
3. Show available memory and disk capacity.
4. Ask for a model source.
5. Ask for a workspace when agent capabilities are first used.
6. Explain Ask and Auto trust before enabling tools.

### Workbench layout

The app uses a three-column `NavigationSplitView`.

#### Left sidebar

- New conversation
- Search
- Conversations grouped by workspace
- Models
- Downloads
- Sessions
- Settings

The sidebar is collapsible. Conversation rows show title, workspace, model, updated time, and recoverable/in-progress state.

#### Center surface

The center is normally Chat:

- streamed user and assistant messages;
- inline reasoning disclosure when available;
- compact tool groups attached to the assistant turn;
- permission cards in Ask mode;
- kickoff plan approval and denial;
- error and recovery cards;
- a multiline composer with model selector, workspace context, trust mode, context meter, Stop, and Send.

Models, Downloads, Sessions, and Settings replace the center surface when selected. Returning to Chat restores scroll position and composer draft.

#### Activity inspector

The optional right inspector shows:

- active model, provider, execution mode, quantization, and memory estimate;
- context used and reply budget;
- current phase: resolving, downloading, converting, loading, prefill, decode, tool, subagent, compacting, or idle;
- layer/token progress, bytes read, throughput, and ETA for streaming MLX;
- chronological tool and subagent activity;
- structured errors and worker logs for the current turn.

The inspector is explanatory, not a second control panel. Primary actions remain in the center surface.

### Model Library

All source types are visible at the same hierarchy:

- Local MLX folder
- Hugging Face
- Ollama
- LM Studio
- Custom OpenAI-compatible

Each connection card reports Ready, Needs Setup, Unreachable, Unauthorized, Downloading, Converting, Loading, or Incompatible.

Before activation, a model detail view shows:

- source and local path or endpoint;
- architecture and parameter/weight size when known;
- expected Resident, Generic Streaming, or GLM Streaming mode;
- memory-fit result;
- context length;
- advertised tool support;
- active sampling configuration;
- disk required and disk available;
- compatibility warnings.

Only one local MLX model is active at a time. Switching is an explicit job: validate, unload, load, verify, then update the session. A failed switch leaves the previous model selected when it remains usable.

### Downloads

Hugging Face acquisition is a durable job with Resolve, Download, Convert, and Verify phases. The UI shows bytes, percentage, destination, and the reason for choosing a quantized MLX sibling. Interrupted jobs can resume when supported or restart after cleaning only their partial destination.

GGUF-only repositories explain that LightLX does not run llama.cpp and show the source or MLX model selected from card metadata.

### Visual identity

The LightLX identity is editorial:

- off-white and ink in light mode;
- charcoal and warm white in dark mode;
- restrained red as the product accent and for consequential actions;
- system typography paired with a compact editorial display treatment for section titles;
- flat surfaces, sharp hierarchy, restrained separators, and no gradients or glowing AI effects;
- monospaced numerals for model, context, memory, throughput, and timing data.

The interface follows macOS accessibility settings, supports Reduce Motion and Increase Contrast, and remains fully keyboard navigable.

## Technical architecture

### Process boundary

The SwiftUI app supervises one bundled Python worker process. They communicate through versioned JSON-RPC 2.0 over stdin and stdout, using the same `Content-Length` framing pattern as LightLX's MCP transport. Framing permits arbitrary newlines in streamed text and tool output without making stdout ambiguous.

This boundary is chosen because it:

- avoids an open localhost port;
- isolates Python, MLX, native-extension, and model failures from the app process;
- allows the worker to restart while the window and unsent drafts survive;
- maps token and progress streaming to ordered events;
- keeps the existing Python test surface intact.

Stderr is reserved for worker diagnostics and is drained continuously into rotating local logs. Protocol messages never share stderr.

### Swift targets

- `LightLXApp`: application lifecycle, window restoration, commands, and dependency assembly.
- `WorkbenchFeature`: navigation, chat, composer, inspector, and destination routing.
- `ModelLibraryFeature`: source discovery, connection setup, model details, and activation.
- `DownloadFeature`: acquisition jobs and progress.
- `SessionFeature`: conversation listing, restoration, and recovery.
- `SettingsFeature`: appearance, storage, inference, brain, MCP, and advanced settings.
- `WorkerClient`: worker launch, JSON-RPC transport, event ordering, cancellation, restart, and diagnostics.
- `TrustPolicy`: canonical workspace scopes and permission decisions.

Features depend on typed service protocols rather than the worker transport directly.

### Python service extraction

The Python package gains UI-independent service boundaries:

- `lightlx.inference`: model validation, mode selection, loading, generation, unloading, token/layer progress, and cancellation.
- `lightlx.service.agent`: session construction, turn execution, resume, and the existing agent event bus without terminal printing.
- `lightlx.service.catalog`: model sources, recents, remote probes, and session CRUD without `input()`.
- `lightlx.service.downloads`: Hub resolution and structured acquisition progress.
- `lightlx.worker`: JSON-RPC command dispatch, event serialization, lifecycle, and diagnostics.

Existing MLX engines in `model.py`, `generic.py`, `weights.py`, and `sampler.py` remain the computation layer. The agent loop, providers, tools, MCP, context, sessions, memory, skills, and brain remain Python-owned.

The following terminal coupling is removed from service paths:

- ANSI `StatusLine`, `ChatBar`, and `make_printer`;
- blocking `input()` model and session pickers;
- `print`-based model, sampler, and download progress;
- `os.chdir` for workspace switching;
- `KeyboardInterrupt` as the only cancellation mechanism;
- `MlxLocal` and Hub imports from `cli.py`.

### Protocol

Every message has:

- `protocolVersion`;
- `requestID`;
- `sessionID` when relevant;
- `type`;
- a typed payload.

Initial commands:

- `app.bootstrap`
- `state.get`
- `workspace.select`
- `trust.set`
- `models.list`
- `models.probe`
- `models.activate`
- `models.unload`
- `downloads.start`
- `downloads.cancel`
- `sessions.list`
- `sessions.open`
- `sessions.delete`
- `chat.send`
- `chat.cancel`
- `chat.resume`
- `permission.resolve`
- `settings.update`
- `worker.shutdown`

Initial events:

- `worker.ready`
- `worker.error`
- `state.changed`
- `model.status`
- `download.progress`
- `download.completed`
- `chat.started`
- `chat.token`
- `chat.completed`
- `chat.cancelled`
- `inference.progress`
- `tool.started`
- `tool.permissionRequested`
- `tool.completed`
- `subagent.started`
- `subagent.progress`
- `subagent.completed`
- `context.changed`
- `session.checkpointed`
- `error.raised`

Events for a request have a monotonically increasing sequence number. Swift discards duplicates, buffers brief out-of-order delivery, and treats a sequence gap as a recoverable protocol error.

### Cancellation

Each long-running Python operation receives a cooperative cancellation token:

- resident generation checks between yielded tokens;
- streaming generation checks between layers and tokens;
- HTTP streaming checks between chunks and closes the response;
- downloads check between transfer updates;
- subagents and tools check before starting the next operation;
- shell commands run in a process group that can receive terminate, then kill.

Stop sends `chat.cancel`. The UI immediately enters Stopping. If no terminal event arrives within five seconds, it offers Force Restart Worker. Partial assistant text and the last checkpoint remain visible and recoverable.

Cancellation escalation is cooperative cancel, then `SIGINT`, then terminate, and finally kill. The app never automatically replays an interrupted turn because it may already have executed mutating tools.

### Worker lifecycle

The app starts the worker lazily when the first backend operation is needed. It waits for `worker.ready` with protocol and runtime versions.

On unexpected exit:

1. Preserve UI state, draft, streamed partial text, and pending permission cards.
2. Mark active operations Interrupted.
3. Show Recovery with restart and log actions.
4. Restart only after user action, except one automatic restart allowed before any model is loaded.
5. Rehydrate the selected session from its last atomic checkpoint.

Protocol-version incompatibility blocks operation and presents a repair/reinstall message rather than attempting partial compatibility.

## Trust and permissions

Trust is stored against a canonical workspace path.

### Ask mode

Ask mode previews file writes, edits, shell commands, and external MCP mutations. The permission card shows:

- action and tool;
- canonical target path or endpoint;
- command or concise diff;
- likely impact;
- Allow Once, Always Allow for Workspace, and Deny.

### Auto mode

Auto mode permits normal file and shell operations inside the trusted workspace. It does not bypass confirmation for:

- paths outside the workspace;
- privilege escalation;
- destructive operations without a recoverable source;
- credentials and protected locations;
- purchases, deployments, DNS changes, or other sensitive MCP mutations.

The worker enforces policy independently of the Swift UI. UI confirmation is not the security boundary.

## State and migration

App-owned data lives under `~/Library/Application Support/LightLX`. Cache and logs use the corresponding macOS Library locations. The Python state root becomes configurable at worker startup rather than being fixed to import-time `~/.lightlx` constants. Model libraries remain in user-selected folders and are referenced by security-scoped bookmarks.

On first launch, the app detects `~/.lightlx` and offers migration. Migration:

1. Creates a timestamped backup.
2. Copies and validates state, sessions, memory, brain, skills, and MCP configuration.
3. Rewrites model paths only after validating them.
4. Leaves the original untouched.
5. Records a migration version for idempotency.

State and session writes remain atomic. Swift view state is separate from Python domain state; the worker remains authoritative for model, session, and operation state.

## Packaging and distribution

The release artifact is an arm64-only macOS `.app` with:

- SwiftUI executable;
- bundled Python 3.12 runtime;
- pinned LightLX Python package and an exact arm64 wheelhouse for every dependency;
- MLX native libraries compatible with the deployment target;
- worker launcher and protocol metadata;
- licenses and notices.

The bundle preserves package metadata and runtime resources required by Transformers, tokenizers, MLX, and native extensions. It does not use a one-file freezer that extracts dependencies at launch.

The app is hardened-runtime signed and notarized. CI builds in a clean environment, verifies that no dependency resolves from the developer machine, signs nested Mach-O libraries, Python extensions, the Python framework, and helper executable inside-out, signs the outer app last, notarizes the archive, and runs a clean-user smoke test.

The application bundle never contains model weights. The app validates free disk space before downloads and supports moving the model library.

The first release does not use the macOS App Sandbox because arbitrary user-selected workspaces, subprocess tools, MCP servers, and locally hosted model services conflict with sandbox constraints. Hardened runtime, explicit trust policy, canonical path enforcement, and user-visible tool approvals provide the safety boundary.

Core model loading and chat require no system Python or package manager. Optional shell, Git, `npx`, and MCP workflows may depend on user-installed executables; the UI reports missing executables with setup guidance rather than failing the worker.

Hugging Face model code is a separate trust boundary. Tokenizers load with `trust_remote_code=False` by default. If a model requires repository code, activation stops and presents the repository, pinned revision, files involved, and risk. Running that code requires explicit per-model approval and occurs only in the isolated Python worker; workspace Auto trust never grants model-code trust.

## Error handling

Errors use stable codes plus a user-facing summary, technical detail, recovery actions, and optional log reference.

Major recovery states:

- Worker failed to start
- Worker crashed
- Model incompatible
- Model exceeds safe memory budget
- Model load failed
- Remote backend unreachable or unauthorized
- Download interrupted or corrupt
- Tool denied
- Tool failed
- Context exhausted
- Session migration failed
- Protocol incompatible

Errors stay attached to the operation that produced them. Toasts are reserved for transient confirmations; failures requiring decisions use inline recovery cards.

## Testing

### Python

- Preserve the existing suite during extraction.
- Add service tests for model loading, progress events, cancellation, worker dispatch, permission enforcement, migration, checkpoints, and crash recovery.
- Add protocol fixtures for every command and event.

### Swift

- Test reducers and view models for ordered events, duplicate events, sequence gaps, restoration, model switching, confirmation queues, cancellation, and worker restart.
- Snapshot first launch, empty chat, active chat, streaming progress, permission request, model library, download, settings, and recovery states in light, dark, increased-contrast, and large-text configurations.
- Test keyboard navigation and VoiceOver labels for all primary workflows.

### Integration

Run the Python worker as a subprocess against deterministic fake providers and models. Verify request correlation, token streaming, progress, permission round trips, cancellation, restart, and session rehydration.

### Packaged application acceptance

A clean Apple Silicon user must be able to:

1. Install and launch without system Python.
2. Complete readiness checks.
3. Select a local MLX model.
4. Download and activate a Hugging Face model.
5. Connect to Ollama, LM Studio, and a custom OpenAI-compatible endpoint.
6. Open a workspace and complete an Ask-mode edit.
7. Switch to Auto mode for that workspace.
8. Stop resident and streaming generation.
9. Recover from a killed worker.
10. Relaunch into the previous conversation.
11. Move the external model library.
12. Remove the app without deleting external models.

## Delivery sequence

1. Extract and test UI-independent Python inference, catalog, download, and agent services.
2. Define protocol fixtures and implement the supervised worker.
3. Build the Swift worker client and restoration shell.
4. Build the Workbench chat, composer, activity inspector, and session navigation.
5. Build the Model Library, connection setup, downloads, and first-run readiness.
6. Build trust policy, permission cards, cancellation, diagnostics, and recovery.
7. Build settings, migration, accessibility, and editorial visual polish.
8. Package, sign, notarize, and pass clean-machine acceptance.
9. Remove the terminal entry flow and update documentation only after acceptance passes.

## Success criteria

- A new user reaches a first response without opening Terminal.
- A returning user resumes the last workspace and conversation automatically.
- Every long-running operation exposes progress and can be stopped or recovered.
- No Python or MLX crash takes down the SwiftUI window.
- Ask mode prevents unapproved workspace mutations.
- Auto mode remains bounded by worker-enforced trust policy.
- Existing inference and agent behavior remains covered by Python regressions.
- The signed app runs on a clean supported Apple Silicon Mac without system Python.
