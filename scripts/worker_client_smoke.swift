import Foundation

@main
struct WorkerClientSmoke {
    static func main() async throws {
        let state = FileManager.default.temporaryDirectory.appendingPathComponent("lightlx-swift-smoke-\(UUID().uuidString)")
        let command = WorkerCommand(executable: "/usr/bin/env", arguments: ["python3", "-m", "lightlx.worker", "--state-dir", state.path])
        let client = WorkerClient(command: command)
        FileHandle.standardOutput.write(Data("starting\n".utf8))
        try await client.start()
        FileHandle.standardOutput.write(Data("ready\n".utf8))
        _ = try await client.request(method: "app.bootstrap")
        FileHandle.standardOutput.write(Data("bootstrapped\n".utf8))
        let response = try await client.request(method: "state.get")
        guard response["prefs"] != nil else { throw NSError(domain: "LightLX", code: 1) }
        await client.stop()
        print("swift worker client acceptance: PASS")
    }
}
