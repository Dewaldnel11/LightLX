import Foundation
import Darwin

public struct WorkerCommand: Sendable {
    public var executable: String
    public var arguments: [String]
    public var environment: [String: String]
    public init(executable: String, arguments: [String] = [], environment: [String: String] = [:]) { self.executable = executable; self.arguments = arguments; self.environment = environment }
}

public protocol WorkerLaunching: Sendable { func launch(_ command: WorkerCommand) throws -> WorkerProcess }
public protocol WorkerProcess: AnyObject, Sendable {
    var stdin: FileHandle { get }; var stdout: FileHandle { get }; var stderr: FileHandle { get }
    var terminationStatus: Int32 { get }; var isRunning: Bool { get }
    func run() throws; func interrupt(); func terminate(); func forceKill()
}

public enum WorkerClientError: Error, Equatable { case notRunning, startupTimeout, processExited(Int32), protocolMismatch, transport(String), sequenceGap }

public final class ProcessWorker: WorkerProcess, @unchecked Sendable {
    private let process: Process
    public let stdin: FileHandle; public let stdout: FileHandle; public let stderr: FileHandle
    public var terminationStatus: Int32 { process.isRunning ? 0 : process.terminationStatus }; public var isRunning: Bool { process.isRunning }
    init(process: Process, stdin: FileHandle, stdout: FileHandle, stderr: FileHandle) { self.process = process; self.stdin = stdin; self.stdout = stdout; self.stderr = stderr }
    public func run() throws { try process.run() }
    public func interrupt() { Darwin.kill(process.processIdentifier, SIGINT) }
    public func terminate() { process.terminate() }
    public func forceKill() { Darwin.kill(process.processIdentifier, SIGKILL) }
}

public struct SystemWorkerLauncher: WorkerLaunching {
    public let command: WorkerCommand
    public init(command: WorkerCommand) { self.command = command }
    public func launch(_ command: WorkerCommand) throws -> WorkerProcess {
        let p = Process(); let input = Pipe(); let output = Pipe(); let errors = Pipe()
        p.executableURL = URL(fileURLWithPath: command.executable); p.arguments = command.arguments; p.standardInput = input; p.standardOutput = output; p.standardError = errors
        if !command.environment.isEmpty { p.environment = ProcessInfo.processInfo.environment.merging(command.environment) { _, new in new } }
        try p.run(); return ProcessWorker(process: p, stdin: input.fileHandleForWriting, stdout: output.fileHandleForReading, stderr: errors.fileHandleForReading)
    }
    public func launch() throws -> WorkerProcess { try launch(command) }
}

public actor WorkerClient {
    public private(set) var state: WorkerState = .stopped
    public private(set) var latestChatRequestID: Int64?
    public private(set) var diagnostics = ""
    public let events: AsyncStream<WorkerEvent>
    public let states: AsyncStream<WorkerState>
    private let command: WorkerCommand
    private let launcher: any WorkerLaunching
    private let diagnosticsURL: URL?
    private var process: WorkerProcess?
    private var nextID: Int64 = 1
    private var pending: [Int64: CheckedContinuation<JSONValue, Error>] = [:]
    private var eventContinuation: AsyncStream<WorkerEvent>.Continuation?
    private var stateContinuation: AsyncStream<WorkerState>.Continuation?
    private var framer = ContentLengthFramer()
    private var sequencers: [String: EventSequencer] = [:]
    private var readerTask: Task<Void, Never>?
    private var stderrTask: Task<Void, Never>?
    private var expectedStop = false
    private var processGeneration = 0

    public init(command: WorkerCommand, launcher: (any WorkerLaunching)? = nil, diagnosticsURL: URL? = nil) {
        self.command = command; self.launcher = launcher ?? SystemWorkerLauncher(command: command); self.diagnosticsURL = diagnosticsURL
        var eventContinuation: AsyncStream<WorkerEvent>.Continuation?
        self.events = AsyncStream { eventContinuation = $0 }
        self.eventContinuation = eventContinuation
        var stateContinuation: AsyncStream<WorkerState>.Continuation?
        self.states = AsyncStream { stateContinuation = $0 }
        self.stateContinuation = stateContinuation
        stateContinuation?.yield(.stopped)
    }
    public func start() async throws {
        guard process == nil else { return }; transition(to: .starting)
        expectedStop = false
        latestChatRequestID = nil
        processGeneration += 1
        let generation = processGeneration
        do {
            let p = try launcher.launch(command); process = p
            stderrTask = Task.detached { [weak self, stderr = p.stderr] in
                while !Task.isCancelled { let data = stderr.availableData; if data.isEmpty { break }; await self?.appendDiagnostics(data) }
            }
            readerTask = Task.detached { [weak self, stdout = p.stdout] in
                while !Task.isCancelled {
                    let data = stdout.availableData
                    if data.isEmpty { break }
                    await self?.consume(data)
                }
                if !Task.isCancelled {
                    await self?.processExited(p.terminationStatus, generation: generation)
                }
            }
            try await waitForReady()
        }
        catch { transition(to: .failed(String(describing: error))); failPending(error); throw error }
    }
    public func request(method: String, params: JSONValue? = nil) async throws -> JSONValue {
        guard process != nil, state == .ready else { throw WorkerClientError.notRunning }
        let id = nextID; nextID += 1; let envelope = WorkerEnvelope(id: id, method: method, params: params)
        if method == "chat.send" || method == "chat.resume" { latestChatRequestID = id }
        return try await withCheckedThrowingContinuation { continuation in
            pending[id] = continuation
            Task { [weak self] in
                do { let data = try ContentLengthFramer.encode(envelope); try await self?.write(data) }
                catch { await self?.resolve(id: id, result: .failure(error)) }
            }
        }
    }
    public func cancel(requestID: Int64) async { _ = try? await request(method: "chat.cancel", params: .object(["requestID": .number(Double(requestID))])) }
    public func cancelLatestChat() async { if let id = latestChatRequestID { await cancel(requestID: id) } }
    public func restart() async throws { await stop(); try await start() }
    public func stop() async {
        expectedStop = true
        processGeneration += 1
        readerTask?.cancel()
        stderrTask?.cancel()
        readerTask = nil
        stderrTask = nil
        if let running = process {
            running.interrupt()
            await waitForExit(running, attempts: 5)
            if running.isRunning {
                running.terminate()
                await waitForExit(running, attempts: 10)
            }
            if running.isRunning {
                running.forceKill()
                await waitForExit(running, attempts: 10)
            }
        }
        process = nil
        transition(to: .stopped)
        failPending(WorkerClientError.notRunning)
    }

    private func waitForReady() async throws {
        for _ in 0..<100 { if state == .ready { return }; if case .failed(let message) = state { throw WorkerClientError.transport(message) }; try await Task.sleep(for: .milliseconds(50)) }
        throw WorkerClientError.startupTimeout
    }
    private func write(_ data: Data) async throws { guard let process else { throw WorkerClientError.notRunning }; try process.stdin.write(contentsOf: data) }
    private func consume(_ data: Data) async {
        do { for body in try framer.append(data) { let envelope = try JSONDecoder().decode(WorkerEnvelope.self, from: body); await receive(envelope) } }
        catch { transition(to: .failed(String(describing: error))); failPending(error) }
    }
    private func processExited(_ status: Int32, generation: Int) {
        guard generation == processGeneration else { return }
        process = nil
        readerTask = nil
        stderrTask?.cancel()
        stderrTask = nil
        if expectedStop { transition(to: .stopped); return }
        let error = WorkerClientError.processExited(status)
        transition(to: .failed(String(describing: error)))
        failPending(error)
    }
    private func appendDiagnostics(_ data: Data) {
        diagnostics = String((diagnostics + (String(data: data, encoding: .utf8) ?? "")).suffix(32_000))
        guard let diagnosticsURL else { return }
        do {
            let fm = FileManager.default; try fm.createDirectory(at: diagnosticsURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            if fm.fileExists(atPath: diagnosticsURL.path), (try? fm.attributesOfItem(atPath: diagnosticsURL.path)[.size] as? NSNumber)?.intValue ?? 0 > 1_000_000 {
                let rotated = diagnosticsURL.appendingPathExtension("1"); try? fm.removeItem(at: rotated); try fm.moveItem(at: diagnosticsURL, to: rotated)
            }
            if !fm.fileExists(atPath: diagnosticsURL.path) { fm.createFile(atPath: diagnosticsURL.path, contents: nil) }
            let handle = try FileHandle(forWritingTo: diagnosticsURL); try handle.seekToEnd(); try handle.write(contentsOf: data); try handle.close()
        } catch { /* diagnostics must never take down the worker client */ }
    }
    private func receive(_ envelope: WorkerEnvelope) async {
        if let id = envelope.id, let error = envelope.error { resolve(id: id, result: .failure(error)); return }
        if let id = envelope.id, let result = envelope.result { resolve(id: id, result: .success(result)); return }
        guard let method = envelope.method, method.hasPrefix("notifications/"), case .object(let params) = envelope.params else { return }
        let eventType = String(method.dropFirst("notifications/".count))
        if eventType == "worker.ready" {
            if case .string(let version)? = params["protocolVersion"], version != "1.0" {
                transition(to: .failed("protocol mismatch"))
                failPending(WorkerClientError.protocolMismatch)
                return
            }
            transition(to: .ready)
        }
        let event = WorkerEvent(type: eventType, requestID: params["requestID"].flatMap(Self.stringValue) ?? params["requestID"].flatMap(Self.numberStringValue), sessionID: params["sessionID"].flatMap(Self.stringValue), sequence: params["seq"].flatMap(Self.intValue) ?? 0, payload: .object(params))
        let streamKey = event.requestID ?? "worker"
        var sequencer = sequencers[streamKey] ?? EventSequencer()
        do {
            let ordered = try sequencer.accept(event)
            for event in ordered { eventContinuation?.yield(event) }
            sequencers[streamKey] = sequencer
        } catch is SequenceGapError {
            transition(to: .failed("sequence gap"))
            failPending(WorkerClientError.sequenceGap)
        } catch {
            transition(to: .failed("event sequencing failed"))
            failPending(WorkerClientError.transport(String(describing: error)))
        }
    }
    private static func stringValue(_ value: JSONValue) -> String? { if case .string(let v) = value { return v }; return nil }
    private static func intValue(_ value: JSONValue) -> Int? { if case .number(let v) = value { return Int(v) }; return nil }
    private static func numberStringValue(_ value: JSONValue) -> String? { if case .number(let v) = value { return String(Int64(v)) }; return nil }
    private func waitForExit(_ process: WorkerProcess, attempts: Int) async {
        for _ in 0..<attempts where process.isRunning {
            try? await Task.sleep(for: .milliseconds(50))
        }
    }
    private func transition(to newState: WorkerState) {
        guard state != newState else { return }
        state = newState
        stateContinuation?.yield(newState)
    }
    private func resolve(id: Int64, result: Result<JSONValue, Error>) { guard let c = pending.removeValue(forKey: id) else { return }; c.resume(with: result) }
    private func failPending(_ error: Error) { for (_, c) in pending { c.resume(throwing: error) }; pending.removeAll() }
}
