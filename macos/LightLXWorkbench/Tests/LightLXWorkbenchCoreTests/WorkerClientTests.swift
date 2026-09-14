import Foundation
import XCTest
@testable import LightLXWorkbenchCore

private final class FakeWorkerProcess: WorkerProcess, @unchecked Sendable {
    private let inputPipe = Pipe()
    private let outputPipe = Pipe()
    private let errorPipe = Pipe()
    private var closed = false
    private let ignoresTerminate: Bool

    init(ignoresTerminate: Bool = false) { self.ignoresTerminate = ignoresTerminate }

    var stdin: FileHandle { inputPipe.fileHandleForWriting }
    var stdout: FileHandle { outputPipe.fileHandleForReading }
    var stderr: FileHandle { errorPipe.fileHandleForReading }
    var terminationStatus: Int32 = 0
    var isRunning: Bool { !closed }

    func run() throws {
        try emit(WorkerEnvelope(method: "notifications/worker.ready", params: .object([
            "protocolVersion": .string("1.0"), "requestID": .string("0"), "seq": .number(1), "type": .string("worker.ready")
        ])))
        DispatchQueue.global().async { [weak self] in self?.serve() }
    }

    func terminate() {
        if ignoresTerminate { return }
        close(status: 15)
    }

    func interrupt() {
        if !ignoresTerminate { close(status: 2) }
    }

    func forceKill() { close(status: 9) }

    private func close(status: Int32) {
        guard !closed else { return }
        closed = true
        terminationStatus = status
        try? inputPipe.fileHandleForWriting.close()
        try? outputPipe.fileHandleForWriting.close()
    }

    private func serve() {
        var framer = ContentLengthFramer()
        while !closed {
            let data = inputPipe.fileHandleForReading.availableData
            if data.isEmpty { return }
            guard let bodies = try? framer.append(data) else { return }
            for body in bodies {
                guard let request = try? JSONDecoder().decode(WorkerEnvelope.self, from: body), let id = request.id else { continue }
                let response = WorkerEnvelope(id: id, result: .object(["ok": .bool(true)]))
                try? emit(response)
            }
        }
    }

    private func emit(_ envelope: WorkerEnvelope) throws {
        try outputPipe.fileHandleForWriting.write(contentsOf: ContentLengthFramer.encode(envelope))
    }
}

private struct FakeWorkerLauncher: WorkerLaunching {
    let process: FakeWorkerProcess
    func launch(_ command: WorkerCommand) throws -> WorkerProcess {
        try process.run()
        return process
    }
}

final class WorkerClientTests: XCTestCase {
    func testStopForceKillsWorkerThatIgnoresTermination() async throws {
        let process = FakeWorkerProcess(ignoresTerminate: true)
        let client = WorkerClient(
            command: WorkerCommand(executable: "fake"),
            launcher: FakeWorkerLauncher(process: process)
        )
        try await client.start()

        await client.stop()

        XCTAssertFalse(process.isRunning)
    }

    func testStartsCorrelatesRequestsAndDrainsDiagnostics() async throws {
        let process = FakeWorkerProcess()
        let client = WorkerClient(
            command: WorkerCommand(executable: "fake"),
            launcher: FakeWorkerLauncher(process: process)
        )
        try await client.start()
        let result = try await client.request(method: "state.get")
        XCTAssertEqual(result["ok"], .bool(true))
        await client.stop()
    }

    func testUnexpectedExitFailsClientWithoutReplayingRequest() async throws {
        let process = FakeWorkerProcess()
        let client = WorkerClient(
            command: WorkerCommand(executable: "fake"),
            launcher: FakeWorkerLauncher(process: process)
        )
        try await client.start()
        process.terminate()
        try await Task.sleep(for: .milliseconds(100))
        let state = await client.state
        if case .failed = state { } else { XCTFail("expected failed worker state") }
    }
}
