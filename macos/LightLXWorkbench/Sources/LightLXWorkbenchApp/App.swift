import SwiftUI
import LightLXWorkbenchCore

@main struct LightLXWorkbenchApp: App {
    @StateObject private var model: WorkbenchViewModel
    init() {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("LightLX", isDirectory: true)
        let bundlePython = Bundle.main.resourceURL?.appendingPathComponent("python/bin/python3")
        let bundledPackages = Bundle.main.resourceURL?.appendingPathComponent("python/site-packages")
        let bundledFastIO = Bundle.main.privateFrameworksURL?.appendingPathComponent("liblightlx_fastio.dylib")
        let command: WorkerCommand
        if let bundlePython, FileManager.default.isExecutableFile(atPath: bundlePython.path) {
            var environment = [
                "LIGHTLX_STATE_DIR": support.path,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            ]
            if let bundledPackages { environment["PYTHONPATH"] = bundledPackages.path }
            if let bundledFastIO, FileManager.default.fileExists(atPath: bundledFastIO.path) {
                environment["LIGHTLX_FASTIO_LIB"] = bundledFastIO.path
            }
            command = WorkerCommand(executable: bundlePython.path, arguments: ["-m", "lightlx.worker", "--state-dir", support.path], environment: environment)
        } else {
            command = WorkerCommand(executable: "/usr/bin/env", arguments: ["python3", "-m", "lightlx.worker", "--state-dir", support.path])
        }
        let diagnostics = support.appendingPathComponent("logs/worker.log")
        _model = StateObject(
            wrappedValue: WorkbenchViewModel(
                client: WorkerClient(command: command, diagnosticsURL: diagnostics),
                credentials: KeychainCredentialStore()
            )
        )
    }
    var body: some Scene { WindowGroup("LightLX") { WorkbenchView(model: model).task { model.start() } } }
}
