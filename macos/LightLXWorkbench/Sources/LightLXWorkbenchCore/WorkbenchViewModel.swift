import Foundation
import Combine

public struct ChatMessage: Identifiable, Equatable, Sendable {
    public let id = UUID()
    public var role: String
    public var text: String
    public init(role: String, text: String) { self.role = role; self.text = text }
}
public struct PermissionRequest: Identifiable, Equatable, Sendable { public let id: String; public let tool: String; public let detail: String; public init(id: String, tool: String, detail: String) { self.id = id; self.tool = tool; self.detail = detail } }
public struct ActivityItem: Identifiable, Equatable, Sendable {
    public let id = UUID()
    public let kind: String
    public let title: String
    public let detail: String
    public let timestamp: Date
    public init(kind: String, title: String, detail: String = "", timestamp: Date = Date()) { self.kind = kind; self.title = title; self.detail = detail; self.timestamp = timestamp }
}

@MainActor public final class WorkbenchViewModel: ObservableObject {
    @Published public var snapshot: WorkbenchSnapshot
    @Published public private(set) var workerState: WorkerState = .starting
    @Published public private(set) var recoveryMessage: String?
    @Published public var destination = "chat"
    @Published public var messages: [ChatMessage] = []
    @Published public var composer = ""
    @Published public var isSending = false
    @Published public var activePhase = "idle"
    @Published public var activeModel = "No model selected"
    @Published public var models: [JSONValue] = []
    @Published public var sessions: [JSONValue] = []
    @Published public var downloads: [JSONValue] = []
    @Published public var modelSource = ""
    @Published public var localModelPath = ""
    @Published public var workspacePath = ""
    @Published public var remoteEndpoint = ""
    @Published public var remoteModel = ""
    @Published public var remoteAPIKey = ""
    @Published public var modelLibraryPath = ""
    @Published public var modelLibraryStatus = ""
    @Published public var temperature = 0.1
    @Published public var agentMaxTokens = 0
    @Published public var brainEnabled = false
    @Published public var brainIdleSeconds = 900
    @Published public var settingsStatus = ""
    @Published public var sourceProbes: [String: JSONValue] = [:]
    @Published public var modelDetail: JSONValue?
    @Published public var permissionRequest: PermissionRequest?
    @Published public var kickoffAwaitingApproval = false
    @Published public var activities: [ActivityItem] = []
    @Published public var workerDiagnostics = ""
    @Published public private(set) var contextUsed = 0
    @Published public private(set) var contextWindow = 0
    @Published public private(set) var replyBudget = 0
    @Published public var readinessRequired = true
    @Published public var runtimeReadiness: JSONValue?
    @Published public var migrationOffer: JSONValue?
    public var contextFraction: Double {
        guard contextWindow > 0 else { return 0 }
        return min(max(Double(contextUsed) / Double(contextWindow), 0), 1)
    }
    public let client: WorkerClient
    private let store: RestorationStore
    private var eventObservationStarted = false
    private var stateObservationStarted = false
    private var didAutoRestart = false
    public init(client: WorkerClient, store: RestorationStore = RestorationStore()) {
        self.client = client
        self.store = store
        let restored = store.load() ?? WorkbenchSnapshot()
        self.snapshot = restored
        self.composer = restored.composerDraft
        self.workspacePath = Self.resolveBookmark(restored.workspaceBookmark)?.path ?? restored.workspace ?? ""
        self.modelLibraryPath = Self.resolveBookmark(restored.modelLibraryBookmark)?.path ?? ""
        self.localModelPath = Self.resolveBookmark(restored.localModelBookmark)?.path ?? ""
    }
    public func start() {
        if !eventObservationStarted { eventObservationStarted = true; Task { await observeEvents() } }
        if !stateObservationStarted { stateObservationStarted = true; Task { await observeStates() } }
        Task { await startAndRestore(restart: false) }
    }
    private func startAndRestore(restart: Bool) async {
        do {
            if restart { try await client.restart() } else { try await client.start() }
            workerState = await client.state
            if let bootstrap = try? await client.request(method: "app.bootstrap") {
                runtimeReadiness = bootstrap["readiness"]
                if snapshot.migrationDismissed != true, bootstrap["migration"]?["status"]?.textValue == "available" {
                    migrationOffer = bootstrap["migration"]
                }
            }
            if let state = try? await client.request(method: "state.get"), case .object(let values) = state, case .object(let prefs)? = values["prefs"] {
                if let workspace = prefs["workspace"]?.textValue, !workspace.isEmpty { snapshot.workspace = workspace }
                if let active = prefs["active_model"], case .object(let model) = active { activeModel = model["path"]?.textValue ?? activeModel; snapshot.modelConnectionID = model["id"]?.textValue }
                if let library = prefs["model_library_path"]?.textValue { modelLibraryPath = library }
                if case .number(let value)? = prefs["temperature"] { temperature = value }
                if case .number(let value)? = prefs["agent_max_tokens"] { agentMaxTokens = Int(value) }
                if case .bool(let value)? = prefs["brain.enabled"] { brainEnabled = value }
                if case .number(let value)? = prefs["brain.idle_seconds"] { brainIdleSeconds = Int(value) }
            }
            readinessRequired = snapshot.modelConnectionID == nil
            workspacePath = snapshot.workspace ?? ""
            if let response = try? await client.request(method: "sessions.list"), case .array(let values)? = response["sessions"] { sessions = values }
            if let sessionID = snapshot.sessionID, let response = try? await client.request(method: "sessions.open", params: .object(["sessionID": .string(sessionID)])), case .object(let session)? = response["session"], case .array(let history)? = session["history"] { messages = history.compactMap { value in guard case .object(let item) = value, let role = item["role"]?.textValue, let content = item["content"]?.textValue else { return nil }; return ChatMessage(role: role, text: content) }; if case .string(let plan)? = session["kickoff_plan"] { kickoffAwaitingApproval = !plan.isEmpty } }
            loadDownloads()
            recoveryMessage = nil
        } catch {
            workerState = .failed(String(describing: error))
            recoveryMessage = String(describing: error)
        }
    }
    public func send() {
        let text = composer.trimmingCharacters(in: .whitespacesAndNewlines); guard !text.isEmpty, !isSending else { return }
        composer = ""; snapshot.composerDraft = ""; persist(); submit(text)
    }
    private func submit(_ text: String) {
        messages.append(ChatMessage(role: "user", text: text))
        messages.append(ChatMessage(role: "assistant", text: ""))
        let assistantID = messages.last!.id
        isSending = true
        activePhase = "resolving"
        Task {
            do {
                let result = try await client.request(method: "chat.send", params: .object(["text": .string(text), "workspace": .string(snapshot.workspace ?? "")]))
                let status = result["status"]?.textValue ?? "done"
                kickoffAwaitingApproval = status == "awaiting_approval"
                if let index = messages.firstIndex(where: { $0.id == assistantID }), messages[index].text.isEmpty, let responseText = result["text"]?.textValue, responseText != "—" { messages[index].text = responseText }
            } catch {
                if let index = messages.firstIndex(where: { $0.id == assistantID }) { messages[index].text = "Worker error: \(error)" }
            }
            isSending = false
            activePhase = "idle"
        }
    }
    public func approveKickoff() { guard kickoffAwaitingApproval, !isSending else { return }; kickoffAwaitingApproval = false; submit("/approve") }
    public func denyKickoff() { guard kickoffAwaitingApproval, !isSending else { return }; kickoffAwaitingApproval = false; submit("/deny") }
    public func stop() { guard isSending else { return }; activePhase = "stopping"; Task { await client.cancelLatestChat(); try? await Task.sleep(for: .seconds(5)); if isSending { recoveryMessage = "The worker did not stop within five seconds. Force-restart it to recover without replaying the interrupted turn." } } }
    public func loadModels() { Task { if let response = try? await client.request(method: "models.list"), case .array(let values)? = response["models"] { models = values } } }
    public func probeSource(_ kind: String, url: String? = nil) { var params: [String: JSONValue] = ["kind": .string(kind)]; let endpoint = (url ?? remoteEndpoint).trimmingCharacters(in: .whitespacesAndNewlines); if !endpoint.isEmpty { params["url"] = .string(endpoint) }; let key = remoteAPIKey.trimmingCharacters(in: .whitespacesAndNewlines); if !key.isEmpty { params["api_key"] = .string(key) }; Task { if let result = try? await client.request(method: "models.probe", params: .object(params)) { sourceProbes[kind] = result } } }
    public func activateRemote(kind: String, model: String, endpoint: String, apiKey: String? = nil) { var params: [String: JSONValue] = ["path": .string(model), "kind": .string(kind), "endpoint": .string(endpoint)]; let key = (apiKey ?? remoteAPIKey).trimmingCharacters(in: .whitespacesAndNewlines); if !key.isEmpty { params["api_key"] = .string(key) }; Task { do { let result = try await client.request(method: "models.activate", params: .object(params)); if case .object(let active)? = result["model"] { activeModel = active["path"]?.textValue ?? model; snapshot.modelConnectionID = "\(kind):\(model)"; readinessRequired = false; persist() } } catch { recoveryMessage = String(describing: error) } } }
    public func loadDownloads() { Task { if let response = try? await client.request(method: "downloads.list"), case .array(let values)? = response["downloads"] { downloads = values } } }
    public func cancelDownload(_ value: JSONValue) { guard let id = value["jobID"]?.textValue else { return }; Task { _ = try? await client.request(method: "downloads.cancel", params: .object(["jobID": .string(id)])); loadDownloads() } }
    public func openSession(_ value: JSONValue) {
        guard let id = value["id"]?.textValue else { return }
        Task {
            guard let response = try? await client.request(method: "sessions.open", params: .object(["sessionID": .string(id)])),
                  case .object(let session)? = response["session"],
                  case .array(let history)? = session["history"] else { return }
            messages = history.compactMap { item in
                guard let role = item["role"]?.textValue, let content = item["content"]?.textValue else { return nil }
                return ChatMessage(role: role, text: content)
            }
            if case .string(let plan)? = session["kickoff_plan"] { kickoffAwaitingApproval = !plan.isEmpty } else { kickoffAwaitingApproval = false }
            snapshot.sessionID = id
            persist()
            destination = "chat"
        }
    }
    public func deleteSession(_ value: JSONValue) {
        guard let id = value["id"]?.textValue else { return }
        Task {
            do {
                _ = try await client.request(
                    method: "sessions.delete",
                    params: .object(["sessionID": .string(id)])
                )
                sessions.removeAll { $0["id"]?.textValue == id }
                if snapshot.sessionID == id { newConversation() }
            } catch {
                recoveryMessage = String(describing: error)
            }
        }
    }
    public func newConversation() {
        snapshot.sessionID = nil
        snapshot.composerDraft = ""
        messages = []
        composer = ""
        permissionRequest = nil
        kickoffAwaitingApproval = false
        isSending = false
        activePhase = "idle"
        destination = "chat"
        persist()
    }
    public func activateModel(_ value: String, kind: String = "mlx") { Task { do { let result = try await client.request(method: "models.activate", params: .object(["path": .string(value), "kind": .string(kind)])); if case .object(let model)? = result["model"] { activeModel = (model["path"] ?? .string(value)).textValue; snapshot.modelConnectionID = value; readinessRequired = false; persist() } } catch { recoveryMessage = String(describing: error) } } }
    public func inspectLocalPath() {
        let path = localModelPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !path.isEmpty else { modelDetail = nil; return }
        Task {
            do {
                modelDetail = try await client.request(
                    method: "models.probe",
                    params: .object(["kind": .string("mlx"), "path": .string(path)])
                )
            } catch {
                recoveryMessage = String(describing: error)
            }
        }
    }
    public func chooseLocalModel(_ url: URL, bookmark: Data? = nil) {
        localModelPath = url.path
        snapshot.localModelBookmark = bookmark
        persist()
        inspectLocalPath()
    }
    public func activateLocalPath() { let path = localModelPath.trimmingCharacters(in: .whitespacesAndNewlines); guard !path.isEmpty else { return }; activateModel(path); localModelPath = "" }
    public func unloadModel() { Task { do { _ = try await client.request(method: "models.unload"); activeModel = "No model selected"; snapshot.modelConnectionID = nil; readinessRequired = true; persist() } catch { recoveryMessage = String(describing: error) } } }
    public func startDownload() { let source = modelSource.trimmingCharacters(in: .whitespacesAndNewlines); guard !source.isEmpty else { return }; Task { if let result = try? await client.request(method: "downloads.start", params: .object(["repo": .string(source)])) { downloads.append(result) }; modelSource = "" } }
    public func moveModelLibrary() {
        let path = modelLibraryPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !path.isEmpty else { return }
        modelLibraryStatus = "Moving model library…"
        Task {
            do {
                let result = try await client.request(
                    method: "models.library.move",
                    params: .object(["path": .string(path)])
                )
                if let destination = result["path"]?.textValue { modelLibraryPath = destination }
                modelLibraryStatus = "Model library moved."
                loadModels()
            } catch {
                modelLibraryStatus = "Move failed: \(error)"
            }
        }
    }
    public func chooseModelLibrary(_ url: URL, bookmark: Data? = nil) {
        modelLibraryPath = url.path
        snapshot.modelLibraryBookmark = bookmark
        persist()
    }
    public func resolvePermission(_ decision: String) { guard let request = permissionRequest else { return }; permissionRequest = nil; Task { _ = try? await client.request(method: "permission.resolve", params: .object(["permissionID": .string(request.id), "decision": .string(decision)])) } }
    public func setTrust(_ mode: String) { snapshot.trustMode = mode; persist(); guard let workspace = snapshot.workspace else { return }; Task { _ = try? await client.request(method: "trust.set", params: .object(["workspace": .string(workspace), "mode": .string(mode)])) } }
    public func selectWorkspace() { let path = workspacePath.trimmingCharacters(in: .whitespacesAndNewlines); guard !path.isEmpty else { return }; Task { do { let result = try await client.request(method: "workspace.select", params: .object(["path": .string(path)])); if let selected = result["workspace"]?.textValue { snapshot.workspace = selected; workspacePath = selected; persist() } } catch { recoveryMessage = String(describing: error) } } }
    public func chooseWorkspace(_ url: URL, bookmark: Data? = nil) {
        workspacePath = url.path
        snapshot.workspaceBookmark = bookmark
        persist()
        selectWorkspace()
    }
    public func saveSettings(reloadMCP: Bool = false) {
        settingsStatus = "Saving…"
        let settings: JSONValue = .object([
            "temperature": .number(temperature),
            "agent_max_tokens": .number(Double(max(agentMaxTokens, 0))),
            "brain.enabled": .bool(brainEnabled),
            "brain.idle_seconds": .number(Double(max(brainIdleSeconds, 60))),
            "reload_mcp": .bool(reloadMCP),
        ])
        Task {
            do {
                _ = try await client.request(method: "settings.update", params: .object(["settings": settings]))
                settingsStatus = reloadMCP ? "Settings saved and MCP reloaded." : "Settings saved."
            } catch {
                settingsStatus = "Save failed: \(error)"
            }
        }
    }
    public func migrateLegacyState() {
        Task {
            do {
                let result = try await client.request(method: "state.migrate")
                migrationOffer = result["migration"]
                snapshot.migrationDismissed = true
                persist()
            } catch {
                recoveryMessage = String(describing: error)
            }
        }
    }
    public func dismissMigration() {
        migrationOffer = nil
        snapshot.migrationDismissed = true
        persist()
    }
    public func setInspectorVisible(_ visible: Bool) { snapshot.inspectorVisible = visible; persist() }
    private func observeEvents() async {
        for await event in client.events {
            switch event.type {
            case "chat.token":
                if case .object(let payload) = event.payload, case .string(let text)? = payload["text"], !messages.isEmpty { messages[messages.count - 1].text += text }
            case "chat.started": activePhase = "prefill"
            case "inference.progress": activePhase = "decode"
            case "tool.started":
                activePhase = "tool"
                recordActivity(event, fallbackTitle: "Tool started")
            case "tool.permissionRequested":
                if case .object(let payload) = event.payload { permissionRequest = PermissionRequest(id: payload["permissionID"]?.textValue ?? UUID().uuidString, tool: payload["name"]?.textValue ?? "Tool", detail: payload["detail"]?.textValue ?? "Permission required") }
            case "tool.completed": activePhase = "idle"; recordActivity(event, fallbackTitle: "Tool completed")
            case "subagent.started": activePhase = "subagent"; recordActivity(event, fallbackTitle: "Subagent started")
            case "subagent.progress": activePhase = "subagent"; recordActivity(event, fallbackTitle: "Subagent progress")
            case "subagent.completed": activePhase = "idle"; recordActivity(event, fallbackTitle: "Subagent completed")
            case "download.progress": activePhase = "downloading"; recordActivity(event, fallbackTitle: "Download progress")
            case "download.completed", "download.cancelled": activePhase = "idle"; recordActivity(event, fallbackTitle: event.type == "download.completed" ? "Download completed" : "Download cancelled"); loadDownloads()
            case "model.status": activePhase = "loading"; recordActivity(event, fallbackTitle: "Model status")
            case "context.changed":
                if case .object(let payload) = event.payload {
                    contextUsed = payload["used"]?.intValue ?? contextUsed
                    contextWindow = payload["window"]?.intValue ?? contextWindow
                    replyBudget = payload["replyBudget"]?.intValue ?? replyBudget
                }
            case "error.raised": isSending = false; activePhase = "idle"; recordActivity(event, fallbackTitle: "Operation failed")
            case "chat.completed", "chat.cancelled": isSending = false; activePhase = "idle"
            default: break
            }
        }
    }
    private func recordActivity(_ event: WorkerEvent, fallbackTitle: String) {
        let payload = event.payload
        let title = payload?["name"]?.textValue ?? payload?["repo"]?.textValue ?? fallbackTitle
        let detail = payload?["message"]?.textValue ?? payload?["status"]?.textValue ?? payload?["phase"]?.textValue ?? ""
        activities.append(ActivityItem(kind: event.type, title: title, detail: detail))
        if activities.count > 200 { activities.removeFirst(activities.count - 200) }
    }
    private func observeStates() async {
        for await state in client.states {
            workerState = state
            guard case .failed(let message) = state else { continue }
            isSending = false
            activePhase = "interrupted"
            workerDiagnostics = await client.diagnostics
            if snapshot.modelConnectionID == nil && !didAutoRestart {
                didAutoRestart = true
                await startAndRestore(restart: true)
            } else {
                recoveryMessage = message
            }
        }
    }
    public func restartWorker() { recoveryMessage = nil; activePhase = "starting"; Task { await startAndRestore(restart: true) } }
    public func openModelsFromRecovery() { recoveryMessage = nil; selectDestination("models") }
    public func persist() { try? store.save(snapshot) }
    public func selectDestination(_ value: String) { destination = value; persist() }
    public func updateComposer(_ value: String) { composer = value; snapshot.composerDraft = value; persist() }
    private static func resolveBookmark(_ data: Data?) -> URL? {
        guard let data else { return nil }
        var stale = false
        guard let url = try? URL(
            resolvingBookmarkData: data,
            options: [.withSecurityScope],
            relativeTo: nil,
            bookmarkDataIsStale: &stale
        ) else { return nil }
        _ = url.startAccessingSecurityScopedResource()
        return url
    }
}
