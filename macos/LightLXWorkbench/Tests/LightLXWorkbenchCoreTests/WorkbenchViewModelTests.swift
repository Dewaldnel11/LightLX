import Foundation
import XCTest
@testable import LightLXWorkbenchCore

private final class RestartableFakeProcess: WorkerProcess, @unchecked Sendable {
    private let inputPipe = Pipe()
    private let outputPipe = Pipe()
    private let errorPipe = Pipe()
    private let lock = NSLock()
    private var started = false
    private var closed = false
    private let response: @Sendable (WorkerEnvelope) -> JSONValue

    init(response: @escaping @Sendable (WorkerEnvelope) -> JSONValue = { _ in .object(["ok": .bool(true)]) }) {
        self.response = response
    }

    var stdin: FileHandle { inputPipe.fileHandleForWriting }
    var stdout: FileHandle { outputPipe.fileHandleForReading }
    var stderr: FileHandle { errorPipe.fileHandleForReading }
    var terminationStatus: Int32 = 0
    var isRunning: Bool { lock.withLock { started && !closed } }

    func run() throws {
        lock.withLock { started = true }
        try emit(WorkerEnvelope(method: "notifications/worker.ready", params: .object([
            "protocolVersion": .string("1.0"),
            "requestID": .string("0"),
            "seq": .number(1),
            "type": .string("worker.ready"),
        ])))
        DispatchQueue.global().async { [weak self] in self?.serve() }
    }

    func terminate() {
        lock.withLock {
            guard !closed else { return }
            closed = true
            terminationStatus = 15
        }
        try? inputPipe.fileHandleForWriting.close()
        try? outputPipe.fileHandleForWriting.close()
    }

    func interrupt() { terminate() }
    func forceKill() { terminate() }

    private func serve() {
        var framer = ContentLengthFramer()
        while isRunning {
            let data = inputPipe.fileHandleForReading.availableData
            if data.isEmpty { return }
            guard let bodies = try? framer.append(data) else { return }
            for body in bodies {
                guard let request = try? JSONDecoder().decode(WorkerEnvelope.self, from: body),
                      let id = request.id else { continue }
                try? emit(WorkerEnvelope(id: id, result: response(request)))
            }
        }
    }

    private func emit(_ envelope: WorkerEnvelope) throws {
        try outputPipe.fileHandleForWriting.write(contentsOf: ContentLengthFramer.encode(envelope))
    }

    func emitEvent(_ type: String, requestID: String, sequence: Int, payload: [String: JSONValue]) throws {
        try emit(WorkerEnvelope(method: "notifications/\(type)", params: .object([
            "type": .string(type),
            "requestID": .string(requestID),
            "seq": .number(Double(sequence)),
        ].merging(payload) { _, payload in payload })))
    }
}

private final class RestartableFakeLauncher: WorkerLaunching, @unchecked Sendable {
    private let lock = NSLock()
    private var processes: [RestartableFakeProcess]

    init(_ processes: [RestartableFakeProcess]) { self.processes = processes }

    func launch(_ command: WorkerCommand) throws -> WorkerProcess {
        let process = try lock.withLock { () throws -> RestartableFakeProcess in
            guard !processes.isEmpty else { throw WorkerClientError.transport("no fake process") }
            return processes.removeFirst()
        }
        try process.run()
        return process
    }
}

final class WorkbenchViewModelTests: XCTestCase {
    @MainActor
    func testOpeningSessionRestoresPendingKickoffApproval() async throws {
        let process = RestartableFakeProcess { request in
            if request.method == "sessions.open" {
                return .object(["session": .object([
                    "id": .string("planned"),
                    "history": .array([]),
                    "kickoff_plan": .string("# Plan"),
                ])])
            }
            return .object(["ok": .bool(true)])
        }
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }

        model.openSession(.object(["id": .string("planned")]))

        try await waitUntil { model.snapshot.sessionID == "planned" }
        XCTAssertTrue(model.kickoffAwaitingApproval)
        await client.stop()
    }

    @MainActor
    func testKickoffResultShowsApprovalCardUntilDecision() async throws {
        let process = RestartableFakeProcess { request in
            guard request.method == "chat.send" else { return .object(["ok": .bool(true)]) }
            if request.params?["text"] == .string("/kickoff fix recovery") {
                return .object(["status": .string("awaiting_approval"), "text": .string("# Plan")])
            }
            return .object(["status": .string("done"), "text": .string("approved")])
        }
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }

        model.composer = "/kickoff fix recovery"
        model.send()
        try await waitUntil { model.kickoffAwaitingApproval }

        model.approveKickoff()
        try await waitUntil { !model.kickoffAwaitingApproval && !model.isSending }
        XCTAssertEqual(model.messages.last?.role, "assistant")
        await client.stop()
    }

    @MainActor
    func testActivityInspectorKeepsChronologicalToolEvents() async throws {
        let process = RestartableFakeProcess()
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }

        try process.emitEvent("tool.started", requestID: "7", sequence: 1, payload: ["name": .string("bash")])
        try process.emitEvent("tool.completed", requestID: "7", sequence: 2, payload: ["name": .string("bash"), "status": .string("ok")])

        try await waitUntil { model.activities.count == 2 }
        XCTAssertEqual(model.activities.map(\.kind), ["tool.started", "tool.completed"])
        XCTAssertEqual(model.activities.map(\.title), ["bash", "bash"])
        XCTAssertEqual(model.activePhase, "idle")
        await client.stop()
    }

    @MainActor
    func testContextEventUpdatesComposerBudget() async throws {
        let process = RestartableFakeProcess()
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }

        try process.emitEvent("context.changed", requestID: "8", sequence: 1, payload: [
            "used": .number(2_048),
            "window": .number(8_192),
            "replyBudget": .number(4_096),
        ])

        try await waitUntil { model.contextUsed == 2_048 }
        XCTAssertEqual(model.contextWindow, 8_192)
        XCTAssertEqual(model.replyBudget, 4_096)
        XCTAssertEqual(model.contextFraction, 0.25, accuracy: 0.001)
        await client.stop()
    }

    @MainActor
    func testStopImmediatelyEntersStoppingPhase() async throws {
        let process = RestartableFakeProcess { request in
            if request.method == "chat.send" {
                Thread.sleep(forTimeInterval: 0.2)
                return .object(["status": .string("done"), "text": .string("late")])
            }
            return .object(["ok": .bool(true)])
        }
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }
        model.composer = "generate"
        model.send()
        XCTAssertTrue(model.isSending)

        model.stop()

        XCTAssertEqual(model.activePhase, "stopping")
        await client.stop()
    }

    @MainActor
    func testDeleteSessionRemovesOnlyConfirmedSession() async throws {
        let process = RestartableFakeProcess { request in
            if request.method == "sessions.delete", request.params?["sessionID"] == .string("delete-me") {
                return .object(["ok": .bool(true), "sessionID": .string("delete-me")])
            }
            return .object(["ok": .bool(true)])
        }
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }
        model.sessions = [
            .object(["id": .string("keep-me"), "title": .string("Keep")]),
            .object(["id": .string("delete-me"), "title": .string("Delete")]),
        ]

        model.deleteSession(model.sessions[1])

        try await waitUntil { model.sessions.count == 1 }
        XCTAssertEqual(model.sessions[0]["id"], .string("keep-me"))
        await client.stop()
    }

    @MainActor
    func testNewConversationClearsActiveSessionMessagesAndDraft() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let store = RestorationStore(directory: directory)
        var snapshot = WorkbenchSnapshot()
        snapshot.sessionID = "old-session"
        snapshot.composerDraft = "unfinished"
        try store.save(snapshot)
        let model = WorkbenchViewModel(
            client: WorkerClient(command: WorkerCommand(executable: "fake")),
            store: store
        )
        model.messages = [ChatMessage(role: "assistant", text: "old reply")]
        model.destination = "settings"

        model.newConversation()

        XCTAssertNil(model.snapshot.sessionID)
        XCTAssertEqual(model.messages, [])
        XCTAssertEqual(model.composer, "")
        XCTAssertEqual(model.destination, "chat")
        XCTAssertEqual(store.load()?.composerDraft, "")
    }

    @MainActor
    func testFirstSendCreatesAndPersistsConversationIdentity() async throws {
        let process = RestartableFakeProcess { request in
            if request.method == "chat.send" {
                return .object(["status": .string("done"), "text": .string("reply")])
            }
            return .object(["ok": .bool(true)])
        }
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let store = RestorationStore(directory: directory)
        let model = WorkbenchViewModel(client: client, store: store)
        model.start()
        try await waitUntil { model.workerState == .ready }

        model.composer = "hello"
        model.send()

        try await waitUntil { model.snapshot.sessionID != nil && !model.isSending }
        XCTAssertEqual(store.load()?.sessionID, model.snapshot.sessionID)
        await client.stop()
    }

    @MainActor
    func testMoveModelLibraryPublishesWorkerDestination() async throws {
        let destination = "/Volumes/Models/LightLX"
        let process = RestartableFakeProcess { request in
            guard request.method == "models.library.move",
                  request.params?["path"] == .string(destination) else {
                return .object(["ok": .bool(true)])
            }
            return .object(["ok": .bool(true), "path": .string(destination)])
        }
        let client = WorkerClient(
            command: WorkerCommand(executable: "fake"),
            launcher: RestartableFakeLauncher([process])
        )
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }

        model.modelLibraryPath = destination
        model.moveModelLibrary()

        try await waitUntil { model.modelLibraryStatus == "Model library moved." }
        XCTAssertEqual(model.modelLibraryPath, destination)
        await client.stop()
    }

    @MainActor
    func testInspectLocalModelPublishesPreflightDetails() async throws {
        let expectedPath = "/models/demo"
        let process = RestartableFakeProcess { request in
            guard request.method == "models.probe",
                  request.params?["kind"] == .string("mlx"),
                  request.params?["path"] == .string(expectedPath) else {
                return .object(["ok": .bool(true)])
            }
            return .object([
                "ok": .bool(true),
                "path": .string(expectedPath),
                "architecture": .string("qwen2"),
                "mode": .string("resident"),
            ])
        }
        let client = WorkerClient(
            command: WorkerCommand(executable: "fake"),
            launcher: RestartableFakeLauncher([process])
        )
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }

        model.localModelPath = expectedPath
        model.inspectLocalPath()

        try await waitUntil { model.modelDetail?["path"] == .string(expectedPath) }
        XCTAssertEqual(model.modelDetail?["mode"], .string("resident"))
        await client.stop()
    }

    func testReadinessInfoExposesResourcesAndMissingModules() {
        let value = JSONValue.object([
            "architecture": .string("arm64"),
            "python": .string("3.12.14"),
            "memoryBytes": .number(17_179_869_184),
            "diskAvailableBytes": .number(536_870_912_000),
            "supported": .bool(false),
            "modules": .object([
                "mlx": .bool(true),
                "mlx_lm": .bool(false),
                "transformers": .bool(true),
            ]),
        ])

        let info = ReadinessInfo(value)

        XCTAssertEqual(info.architecture, "arm64")
        XCTAssertEqual(info.pythonVersion, "3.12.14")
        XCTAssertEqual(info.memoryBytes, 17_179_869_184)
        XCTAssertEqual(info.diskAvailableBytes, 536_870_912_000)
        XCTAssertEqual(info.missingModules, ["mlx_lm"])
        XCTAssertFalse(info.supported)
    }

    @MainActor
    func testUnexpectedExitAutoRestartsOnceBeforeModelActivation() async throws {
        let first = RestartableFakeProcess()
        let second = RestartableFakeProcess()
        let client = WorkerClient(
            command: WorkerCommand(executable: "fake"),
            launcher: RestartableFakeLauncher([first, second])
        )
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))

        model.start()
        try await waitUntil { model.workerState == .ready }
        first.terminate()
        try await waitUntil { second.isRunning && model.workerState == .ready && model.recoveryMessage == nil }
        let state = try await client.request(method: "state.get")
        XCTAssertEqual(state["ok"], .bool(true))
        await client.stop()
    }

    @MainActor
    func testUnexpectedWorkerExitShowsRecoveryAndRestartUsesFreshProcess() async throws {
        let first = RestartableFakeProcess()
        let second = RestartableFakeProcess()
        let client = WorkerClient(
            command: WorkerCommand(executable: "fake"),
            launcher: RestartableFakeLauncher([first, second])
        )
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))

        model.start()
        try await waitUntil { model.workerState == .ready }
        model.snapshot.modelConnectionID = "loaded-model"
        first.terminate()
        try await waitUntil { model.recoveryMessage != nil }

        model.restartWorker()
        try await waitUntil { model.workerState == .ready && model.recoveryMessage == nil }
        let state = try await client.request(method: "state.get")
        XCTAssertEqual(state["ok"], .bool(true))
        await client.stop()
    }

    @MainActor
    func testSubsequentSendForwardsPersistedSessionID() async throws {
        final class SessionIDBox: @unchecked Sendable {
            private let lock = NSLock()
            private var values: [String] = []
            func append(_ id: String) { lock.withLock { values.append(id) } }
            var snapshot: [String] { lock.withLock { values } }
        }
        let box = SessionIDBox()
        let process = RestartableFakeProcess { request in
            if request.method == "chat.send", let sid = request.params?["sessionID"]?.textValue {
                box.append(sid)
                return .object(["status": .string("done"), "text": .string("ok"), "sessionID": .string(sid)])
            }
            return .object(["ok": .bool(true)])
        }
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }

        model.composer = "first"
        model.send()
        try await waitUntil { !model.isSending }
        let firstID = try XCTUnwrap(model.snapshot.sessionID)

        model.composer = "second"
        model.send()
        try await waitUntil { !model.isSending }

        XCTAssertEqual(box.snapshot, [firstID, firstID])
        await client.stop()
    }

    @MainActor
    func testInferenceProgressUpdatesTelemetryAndClearsOnCompletion() async throws {
        let process = RestartableFakeProcess()
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }

        try process.emitEvent("inference.progress", requestID: "9", sequence: 1, payload: [
            "done": .number(39),
            "total": .number(78),
            "gbps": .number(1.5),
            "etaSeconds": .number(20),
        ])
        try await waitUntil { model.inferenceProgressText != nil }
        XCTAssertEqual(model.inferenceFraction ?? 0, 0.5, accuracy: 0.01)
        XCTAssertTrue(model.inferenceProgressText?.contains("Layer 39/78") == true)

        try process.emitEvent("chat.completed", requestID: "9", sequence: 2, payload: ["status": .string("done")])
        try await waitUntil { model.inferenceProgressText == nil }
        XCTAssertNil(model.inferenceFraction)
        await client.stop()
    }

    @MainActor
    func testPermissionRequestPopulatesDiffPreview() async throws {
        let process = RestartableFakeProcess()
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = WorkbenchViewModel(client: client, store: RestorationStore(directory: directory))
        model.start()
        try await waitUntil { model.workerState == .ready }

        try process.emitEvent("tool.permissionRequested", requestID: "12", sequence: 1, payload: [
            "permissionID": .string("perm-1"),
            "name": .string("edit_file"),
            "detail": .string("edit_file foo.py"),
            "preview": .string("--- a/foo.py\n+++ b/foo.py\n-old\n+new"),
        ])
        try await waitUntil { model.permissionRequest != nil }
        XCTAssertEqual(model.permissionRequest?.preview, "--- a/foo.py\n+++ b/foo.py\n-old\n+new")
        await client.stop()
    }

    @MainActor
    func testRemoteAPIKeyStoredInCredentialsNotSnapshot() async throws {
        let credentials = InMemoryCredentialStore()
        let process = RestartableFakeProcess { request in
            if request.method == "models.activate" {
                return .object(["model": .object([
                    "id": .string("openai:gpt-test"),
                    "path": .string("gpt-test"),
                    "kind": .string("openai"),
                    "endpoint": .string("https://api.example.com"),
                ])])
            }
            return .object(["ok": .bool(true)])
        }
        let client = WorkerClient(command: WorkerCommand(executable: "fake"), launcher: RestartableFakeLauncher([process]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let store = RestorationStore(directory: directory)
        let model = WorkbenchViewModel(client: client, store: store, credentials: credentials)
        model.start()
        try await waitUntil { model.workerState == .ready }

        model.activateRemote(kind: "openai", model: "gpt-test", endpoint: "https://api.example.com", apiKey: "sk-secret-123")
        try await waitUntil { model.snapshot.modelConnectionID == "openai:gpt-test" }

        XCTAssertEqual(credentials.read(account: "openai:https://api.example.com"), "sk-secret-123")
        let rawSnapshot = try String(contentsOf: store.url, encoding: .utf8)
        XCTAssertFalse(rawSnapshot.contains("sk-secret-123"))
        await client.stop()
    }

    @MainActor
    private func waitUntil(
        timeout: Duration = .seconds(2),
        condition: @escaping @MainActor () -> Bool
    ) async throws {
        let clock = ContinuousClock()
        let deadline = clock.now.advanced(by: timeout)
        while clock.now < deadline {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTFail("condition was not reached before timeout")
    }
}
