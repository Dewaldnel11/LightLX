# macOS Workbench Phase 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build the native macOS restoration shell and a supervised Swift worker client that speaks LightLX's framed JSON-RPC protocol without blocking the window.

**Architecture:** A Swift package in `macos/LightLXWorkbench` contains pure transport and restoration types, an async `WorkerClient` actor that owns one Python worker process, and a SwiftUI app shell that renders loading, restored workbench, and recovery states. The Python worker remains authoritative for domain state; Swift owns window/layout state and forwards typed requests.

**Tech Stack:** Swift 6.3, Swift Package Manager, SwiftUI, Foundation `Process`/`Pipe`, XCTest, macOS 14+ arm64.

**Spec:** `docs/superpowers/specs/2026-09-08-lightlx-macos-workbench-design.md`

## Global Constraints

- Use JSON-RPC 2.0 over `Content-Length` framing; never use newline-delimited protocol messages.
- Protocol stdout is reserved for framed messages; worker stderr is diagnostics only and must be drained.
- Launch restoration must be non-blocking and must preserve the last workspace, connection, session, sidebar state, widths, trust mode, and draft.
- Unexpected worker exit preserves UI state and presents Recovery; do not replay an interrupted turn automatically.
- Keep the terminal CLI and all existing Python behavior intact.
- No model weights belong in the app bundle.
- No App Sandbox is introduced in this phase.

---

### Task 1: Create the Swift package and protocol model

**Files:**
- Create: `macos/LightLXWorkbench/Package.swift`
- Create: `macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/WorkerProtocol.swift`
- Create: `macos/LightLXWorkbench/Tests/LightLXWorkbenchCoreTests/WorkerProtocolTests.swift`

**Interfaces:**
- `WorkerEnvelope`: Codable JSON-RPC envelope with `jsonrpc`, `id`, `method`, `params`, `result`, and `error`.
- `WorkerEvent`: Codable event with `type`, `requestID`, `sessionID`, `sequence`, and `payload`.
- `WorkerState`: `.starting`, `.ready`, `.stopped`, `.failed(String)`.
- `WorkbenchSnapshot`: Codable restoration state with optional workspace/model/session IDs, sidebar visibility/widths, trust mode, and composer draft.

- [ ] **Step 1: Add the package manifest and test target.**

  Configure a macOS 14 platform, library product `LightLXWorkbenchCore`, executable target `LightLXWorkbenchApp`, and XCTest target `LightLXWorkbenchCoreTests`.

- [ ] **Step 2: Write protocol round-trip tests.**

  Encode a request containing multiline text and assert it decodes with the same method and params. Encode a `chat.token` event with sequence 4 and assert all metadata survives decoding.

- [ ] **Step 3: Implement the Codable protocol types.**

  Use `JSONValue` as a recursive Codable enum so arbitrary worker payloads remain lossless. Use `Int64` request IDs and `Int` sequence numbers. Reject envelopes whose `jsonrpc` is not `2.0` during decoding.

- [ ] **Step 4: Run the focused test.**

  Run: `swift test --package-path macos/LightLXWorkbench --filter WorkerProtocolTests`

  Expected: all protocol tests pass.

---

### Task 2: Implement Content-Length framing and ordered event handling

**Files:**
- Create: `macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/ContentLengthFramer.swift`
- Create: `macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/EventSequencer.swift`
- Create: `macos/LightLXWorkbench/Tests/LightLXWorkbenchCoreTests/FramingTests.swift`
- Create: `macos/LightLXWorkbench/Tests/LightLXWorkbenchCoreTests/EventSequencerTests.swift`

**Interfaces:**
- `ContentLengthFramer.encode(_:) -> Data` and `append(_:) throws -> [Data]`.
- `FramingError`: invalid header, invalid length, oversized message, or truncated message.
- `EventSequencer.accept(_:) -> [WorkerEvent]` and `reset()`; emits duplicates only zero times, buffers a brief gap, and throws `SequenceGapError` when the gap exceeds the configured buffer limit.

- [ ] **Step 1: Write failing framing tests.**

  Test arbitrary newlines and Unicode payloads, split headers/body across multiple appends, two concatenated frames, malformed `Content-Length`, and a body larger than the configured maximum.

- [ ] **Step 2: Implement the incremental parser.**

  Buffer bytes, locate `\r\n\r\n`, parse exactly one non-negative decimal `Content-Length`, wait for the complete UTF-8 JSON body, and leave trailing bytes for the next frame. Default maximum frame size is 16 MiB.

- [ ] **Step 3: Write failing sequence tests.**

  Assert sequence 1 then 2 emits both, duplicate 2 emits nothing, out-of-order 4 then 3 emits 3 and 4 in order, and a persistent gap throws a recoverable error.

- [ ] **Step 4: Implement the sequencer.**

  Track the next expected sequence and a small dictionary of buffered events. A terminal event flushes and clears the request stream. No event is silently reordered across request IDs.

- [ ] **Step 5: Run focused tests.**

  Run: `swift test --package-path macos/LightLXWorkbench --filter 'FramingTests|EventSequencerTests'`

  Expected: all framing and ordering tests pass.

---

### Task 3: Build the supervised WorkerClient

**Files:**
- Create: `macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/WorkerClient.swift`
- Create: `macos/LightLXWorkbench/Tests/LightLXWorkbenchCoreTests/WorkerClientTests.swift`

**Interfaces:**
- `WorkerLaunching` creates a configured `Process`; production implementation launches the bundled `lightlx-worker` with `--state-dir`.
- `WorkerClient` is an actor exposing `start() async`, `request(method:params:) async throws -> JSONValue`, `cancel(requestID:) async`, `restart() async`, `stop() async`, and `events: AsyncStream<WorkerEvent>`.
- `WorkerClientError`: not running, startup timeout, process exited, protocol mismatch, transport failure, sequence gap.

- [ ] **Step 1: Create a fake launcher and write failing client tests.**

  Use connected pipes or an in-memory launcher to send `worker.ready`, respond to a request, emit a multiline token, and simulate exit. Assert request correlation, event delivery, stderr draining, and one automatic restart only before a model has loaded.

- [ ] **Step 2: Implement process supervision.**

  Configure stdin/stdout/stderr pipes, launch asynchronously, continuously read stdout into `ContentLengthFramer`, continuously drain stderr into an in-memory bounded diagnostic buffer, and publish lifecycle state. Never decode diagnostics from stdout.

- [ ] **Step 3: Implement request correlation and startup.**

  Assign monotonically increasing request IDs, await `worker.ready` with protocol version validation, store pending continuations by ID, and resume them on result/error. Fail all pending requests when the process exits.

- [ ] **Step 4: Implement cancellation and restart policy.**

  `cancel(requestID:)` sends `chat.cancel`; `restart()` terminates the process group, clears transport state, and starts a fresh process. Do not replay pending requests. Allow automatic restart only when no model activation has completed; otherwise surface failure to the UI.

- [ ] **Step 5: Run client tests.**

  Run: `swift test --package-path macos/LightLXWorkbench --filter WorkerClientTests`

  Expected: request, event, cancellation, stderr, exit, and restart tests pass.

---

### Task 4: Add restoration persistence and the SwiftUI shell

**Files:**
- Create: `macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/RestorationStore.swift`
- Create: `macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/WorkbenchViewModel.swift`
- Create: `macos/LightLXWorkbench/Sources/LightLXWorkbenchApp/main.swift`
- Create: `macos/LightLXWorkbench/Sources/LightLXWorkbenchApp/WorkbenchView.swift`
- Create: `macos/LightLXWorkbench/Tests/LightLXWorkbenchCoreTests/RestorationTests.swift`

**Interfaces:**
- `RestorationStore.load() -> WorkbenchSnapshot?` and `save(_:) throws`; writes atomically under Application Support/LightLX.
- `WorkbenchViewModel`: `@Published` snapshot, worker state, selected destination, recovery message, and `start()`/`restartWorker()`/`selectDestination(_:)` methods.

- [ ] **Step 1: Write restoration tests.**

  Use a temporary directory and assert snapshot round-trip, corrupt JSON fallback, and atomic replacement retaining the previous valid snapshot after a failed write.

- [ ] **Step 2: Implement the store.**

  Encode a versioned envelope to a temporary file, flush and replace it, and keep corrupt data untouched while returning a recovery-safe default.

- [ ] **Step 3: Implement the non-blocking view model.**

  Load the snapshot synchronously before creating the window, publish `.starting`, start the client in a task, then request `app.bootstrap`, `state.get`, and `sessions.list`. Preserve snapshot and draft on all worker failures.

- [ ] **Step 4: Implement the shell UI.**

  Use `NavigationSplitView` with a left sidebar, center destination, and optional inspector. Render Loading immediately, Chat placeholder after readiness, and Recovery with Restart Worker / Models actions after failure. Persist sidebar visibility, widths, selected destination, and draft on change.

- [ ] **Step 5: Run tests and build the app target.**

  Run: `swift test --package-path macos/LightLXWorkbench` and `swift build --package-path macos/LightLXWorkbench --configuration debug`

  Expected: all Swift tests pass and the executable target builds on arm64 macOS.

---

### Task 5: Integrate the real Python worker and verify the phase gate

**Files:**
- Modify: `macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/WorkerClient.swift`
- Modify: `macos/LightLXWorkbench/Sources/LightLXWorkbenchApp/main.swift`
- Create: `macos/LightLXWorkbench/Tests/LightLXWorkbenchCoreTests/WorkerIntegrationTests.swift`
- Modify: `docs/DESIGN.md`

**Interfaces:**
- The production launcher resolves the bundled worker path from the app bundle, with an explicit development override for the repository's `python -m lightlx.worker`.

- [ ] **Step 1: Add an integration fixture.**

  Launch `python -m lightlx.worker --state-dir <temporary directory>`, send a framed `state.get`, assert a framed JSON-RPC response, then send `worker.shutdown` and assert clean exit. Skip only when the Python runtime or package is unavailable, and report the reason.

- [ ] **Step 2: Wire the development launcher.**

  Keep the worker command configurable through an initializer; production uses the bundle executable, tests use the Python module command. No app code imports Python modules directly.

- [ ] **Step 3: Document the Phase 2 boundary.**

  Update `docs/DESIGN.md` with the Swift target location, worker launch contract, and development verification commands while preserving the existing Python boundary documentation.

- [ ] **Step 4: Run the complete phase gate.**

  Run: `pytest -q`, `python -m compileall -q lightlx tests`, `python -m lightlx.worker --help`, and `swift test --package-path macos/LightLXWorkbench`.

  Expected: Python remains green, worker help succeeds, and all Swift tests pass.

## Self-review checklist

- Protocol, framing, ordering, supervision, restoration, loading, and recovery each have a concrete task and test.
- No task uses newline-delimited JSON, blocks window creation on worker startup, or replays interrupted operations.
- The plan leaves Python/CLI behavior unchanged and does not package model weights.
- Phase 3 can consume `WorkerClient`, `WorkerEvent`, `WorkbenchSnapshot`, and the shell without changing the process boundary.
