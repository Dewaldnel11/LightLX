import AppKit
import SwiftUI
import LightLXWorkbenchCore

struct WorkbenchView: View {
    @ObservedObject var model: WorkbenchViewModel

    var body: some View {
        NavigationSplitView(columnVisibility: Binding(get: { model.snapshot.sidebarVisible ? .all : .detailOnly }, set: { visibility in model.snapshot.sidebarVisible = visibility != .detailOnly; model.persist() })) {
            List(selection: Binding(get: { model.destination }, set: { if let value = $0 { model.selectDestination(value) } })) {
                Section { Button(action: model.newConversation) { Label("New conversation", systemImage: "plus") }.buttonStyle(.plain); Label("Search", systemImage: "magnifyingglass").tag("sessions") }
                Section("Library") { Label("Models", systemImage: "cpu").tag("models"); Label("Downloads", systemImage: "arrow.down.circle").tag("downloads"); Label("Sessions", systemImage: "clock").tag("sessions") }
                Label("Settings", systemImage: "gearshape").tag("settings")
            }.navigationTitle("LightLX")
        } detail: {
            HStack(spacing: 0) {
                Group {
                    if let message = model.recoveryMessage { RecoveryView(message: message, restart: model.restartWorker, openModels: model.openModelsFromRecovery) }
                    else if model.workerState != .ready { LoadingView() }
                    else { destinationView }
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
                if model.snapshot.inspectorVisible { Divider(); InspectorView(model: model).frame(width: model.snapshot.inspectorWidth) }
            }
        }.tint(Color(red: 0.65, green: 0.08, blue: 0.08))
    }

    @ViewBuilder private var destinationView: some View {
        switch model.destination {
        case "models": ModelLibraryView(model: model)
        case "downloads": DownloadsView(model: model)
        case "sessions": SessionsView(model: model)
        case "settings": SettingsView(model: model)
        default: if model.readinessRequired { ReadinessView(model: model) } else { ChatView(model: model) }
        }
    }
}

private struct LoadingView: View { var body: some View { VStack { ProgressView(); Text("Starting LightLX worker…").foregroundStyle(.secondary) } } }
private struct RecoveryView: View { let message: String; let restart: () -> Void; let openModels: () -> Void; var body: some View { VStack(alignment: .leading, spacing: 12) { Text("LightLX needs attention").font(.title2); Text(message).font(.callout).foregroundStyle(.secondary); Button("Restart Worker", action: restart).buttonStyle(.borderedProminent); Button("Open Model Library", action: openModels).buttonStyle(.bordered) }.padding(40) } }
private struct ReadinessView: View {
    @ObservedObject var model: WorkbenchViewModel
    private var runtime: ReadinessInfo { ReadinessInfo(model.runtimeReadiness) }
    private var byteFormatter: ByteCountFormatter { let formatter = ByteCountFormatter(); formatter.allowedUnits = [.useGB, .useTB]; formatter.countStyle = .binary; return formatter }
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Ready when you are").font(.largeTitle.weight(.semibold))
            Text("LightLX is running locally. Choose a model source to begin your first conversation.").foregroundStyle(.secondary)
            Label(runtime.supported ? "Supported runtime: \(runtime.architecture)" : "Runtime needs attention", systemImage: runtime.supported ? "checkmark.circle" : "exclamationmark.triangle")
            Label("Python \(runtime.pythonVersion)", systemImage: "shippingbox")
            Label("\(byteFormatter.string(fromByteCount: runtime.memoryBytes)) memory", systemImage: "memorychip")
            Label("\(byteFormatter.string(fromByteCount: runtime.diskAvailableBytes)) storage available", systemImage: "internaldrive")
            if !runtime.missingModules.isEmpty { Label("Missing bundled modules: \(runtime.missingModules.joined(separator: ", "))", systemImage: "exclamationmark.triangle").foregroundStyle(.red) }
            Label("Worker and state storage ready", systemImage: "checkmark.circle")
            if model.migrationOffer?["status"]?.textValue == "available" {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Previous LightLX data found").font(.headline)
                    Text("Import your terminal-era sessions, memory, brain, skills, trust, and MCP configuration. A timestamped backup is created first, and the original is left untouched.").font(.callout).foregroundStyle(.secondary)
                    HStack { Button("Migrate", action: model.migrateLegacyState).buttonStyle(.borderedProminent); Button("Not now", action: model.dismissMigration).buttonStyle(.bordered) }
                }.padding().background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
            }
            Button("Choose a model source") { model.selectDestination("models") }.buttonStyle(.borderedProminent).disabled(!runtime.supported)
        }.frame(maxWidth: 520, alignment: .leading).padding(40)
    }
}

private struct ChatView: View {
    @ObservedObject var model: WorkbenchViewModel
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack { Text("Workbench").font(.largeTitle.weight(.semibold)); Spacer(); Text(model.activePhase.uppercased()).font(.caption.monospaced()).foregroundStyle(.secondary) }.padding()
            HStack(spacing: 14) {
                Menu(model.activeModel) {
                    ForEach(model.models.indices, id: \.self) { index in
                        if let path = model.models[index]["key"]?.textValue,
                           model.models[index]["kind"]?.textValue == "mlx" {
                            Button(path) { model.activateModel(path) }
                        }
                    }
                    Divider()
                    Button("Open Model Library…") { model.selectDestination("models") }
                }
                Label(model.snapshot.workspace ?? "No workspace", systemImage: "folder")
                    .lineLimit(1).truncationMode(.middle)
                Label(model.snapshot.trustMode.capitalized, systemImage: model.snapshot.trustMode == "auto" ? "bolt.shield" : "hand.raised")
                Spacer()
            }.font(.caption).foregroundStyle(.secondary).padding(.horizontal).padding(.bottom, 8)
            Divider()
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 16) {
                    ForEach(model.messages) { message in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(message.role == "user" ? "YOU" : "LIGHTLX").font(.caption.bold().monospaced()).foregroundStyle(.secondary)
                            RichMessageView(text: message.text, role: message.role)
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if model.kickoffAwaitingApproval { KickoffApprovalCard(approve: model.approveKickoff, deny: model.denyKickoff) }
                    if let request = model.permissionRequest { PermissionCard(request: request, resolve: model.resolvePermission) }
                }.padding()
            }
            Divider()
            if let progressText = model.inferenceProgressText {
                VStack(alignment: .leading, spacing: 4) {
                    if let fraction = model.inferenceFraction {
                        ProgressView(value: fraction)
                    }
                    Text(progressText).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }.padding(.horizontal).padding(.top, 8)
            }
            if model.contextWindow > 0 {
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(value: model.contextFraction)
                    HStack {
                        Text("Context \(model.contextUsed.formatted()) / \(model.contextWindow.formatted())")
                        Spacer()
                        Text("Reply budget \(model.replyBudget.formatted())")
                    }.font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }.padding(.horizontal).padding(.top, 8)
            }
            HStack(alignment: .bottom) {
                TextEditor(text: Binding(get: { model.composer }, set: { model.updateComposer($0) })).frame(minHeight: 44, maxHeight: 110).overlay(RoundedRectangle(cornerRadius: 5).stroke(.separator)).accessibilityLabel("Message")
                if model.isSending { Button("Stop", action: model.stop).buttonStyle(.borderedProminent) }
                else { Button("Send", action: model.send).buttonStyle(.borderedProminent).keyboardShortcut(.return, modifiers: [.command]) }
            }.padding()
        }
    }
}

private struct KickoffApprovalCard: View { let approve: () -> Void; let deny: () -> Void; var body: some View { VStack(alignment: .leading, spacing: 8) { Text("Plan ready for approval").font(.headline); Text("Review the plan above. Implementation starts only after you approve it.").font(.callout).foregroundStyle(.secondary); HStack { Button("Approve and implement", action: approve).buttonStyle(.borderedProminent); Button("Deny", action: deny).buttonStyle(.bordered) } }.padding().background(.quaternary, in: RoundedRectangle(cornerRadius: 8)) } }
private struct PermissionCard: View {
    let request: PermissionRequest
    let resolve: (String) -> Void
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Permission required").font(.headline)
            Text(request.tool).font(.subheadline.bold())
            if !request.preview.isEmpty {
                DiffPreviewView(preview: request.preview)
            } else {
                Text(request.detail).font(.callout).foregroundStyle(.secondary)
            }
            HStack {
                Button("Allow Once") { resolve("allow") }.buttonStyle(.borderedProminent)
                Button("Always Allow") { resolve("always") }.buttonStyle(.bordered)
                Button("Deny") { resolve("deny") }.buttonStyle(.bordered)
            }
        }.padding().background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
    }
}
private struct InspectorView: View {
    @ObservedObject var model: WorkbenchViewModel
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Activity").font(.headline)
            Text(model.activeModel).font(.subheadline)
            LabeledContent("Phase", value: model.activePhase)
            LabeledContent("Trust", value: model.snapshot.trustMode.capitalized)
            if model.snapshot.modelConnectionID != nil { Button("Unload model", action: model.unloadModel).buttonStyle(.bordered) }
            Divider()
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 10) {
                    ForEach(model.activities) { item in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(item.title).font(.callout.weight(.medium))
                            Text(item.kind.replacingOccurrences(of: ".", with: " ").uppercased()).font(.caption2.monospaced()).foregroundStyle(.secondary)
                            if !item.detail.isEmpty { Text(item.detail).font(.caption).foregroundStyle(.secondary) }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if !model.workerDiagnostics.isEmpty {
                        DisclosureGroup("Worker diagnostics") { Text(model.workerDiagnostics).font(.caption.monospaced()).textSelection(.enabled) }
                    }
                }
            }
            Spacer(minLength: 0)
        }.padding()
    }
}

private struct ModelLibraryView: View {
    @ObservedObject var model: WorkbenchViewModel
    var body: some View {
        VStack(alignment: .leading) {
            HStack { Text("Model Library").font(.largeTitle.weight(.semibold)); Spacer(); Button("Refresh", action: model.loadModels) }.padding()
            HStack { TextField("Local MLX model folder", text: $model.localModelPath); Button("Choose…") { chooseDirectory { url, bookmark in model.chooseLocalModel(url, bookmark: bookmark) } }.buttonStyle(.bordered); Button("Inspect", action: model.inspectLocalPath).buttonStyle(.bordered); Button("Activate", action: model.activateLocalPath).buttonStyle(.borderedProminent) }.padding(.horizontal)
            if let detail = model.modelDetail { ModelDetailCard(detail: detail).padding(.horizontal) }
            HStack { TextField("Hugging Face repo", text: $model.modelSource); Button("Download", action: model.startDownload).buttonStyle(.borderedProminent) }.padding(.horizontal)
            HStack { TextField("Remote endpoint (optional)", text: $model.remoteEndpoint); TextField("Remote model (optional)", text: $model.remoteModel); SecureField("API key (optional)", text: $model.remoteAPIKey); Button("Probe remotes") { ["ollama", "lmstudio", "openai"].forEach { model.probeSource($0) } }.buttonStyle(.bordered) }.padding(.horizontal)
            List(model.models.indices, id: \.self) { index in
                if case .object(let row) = model.models[index] {
                    let kind = row["kind"]?.textValue ?? "unknown"
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            VStack(alignment: .leading) { Text((row["label"] ?? row["kind"] ?? .string("Model")).displayText); Text((row["key"] ?? row["url"] ?? .string("Needs setup")).displayText).font(.caption).foregroundStyle(.secondary) }
                            Spacer()
                            if kind == "mlx", case .string(let key)? = row["key"] { Button("Activate") { model.activateModel(key) } }
                            else if ["ollama", "lmstudio", "openai"].contains(kind) { Button("Probe") { model.probeSource(kind) } }
                        }
                        if let probe = model.sourceProbes[kind], case .object(let details) = probe {
                            let isOK = details["ok"]?.textValue == "true"
                            let needsAuth = details["auth_required"]?.textValue == "true"
                            Label(needsAuth ? "Unauthorized" : (isOK ? "Ready" : "Unreachable"), systemImage: needsAuth ? "lock.fill" : (isOK ? "checkmark.circle" : "exclamationmark.triangle"))
                                .font(.caption)
                                .foregroundStyle(needsAuth ? .orange : (isOK ? .green : .secondary))
                        }
                        if let probe = model.sourceProbes[kind], case .object(let details) = probe, case .array(let available)? = details["models"], !available.isEmpty {
                            Text("Available: \(available.map(\.textValue).joined(separator: ", "))").font(.caption).foregroundStyle(.secondary)
                            if let first = available.first, let endpoint = details["url"]?.textValue { Button("Use \(first.textValue)") { model.activateRemote(kind: kind, model: first.textValue, endpoint: endpoint) }.buttonStyle(.bordered) }
                            if !model.remoteModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, let endpoint = details["url"]?.textValue { Button("Use configured model") { model.activateRemote(kind: kind, model: model.remoteModel.trimmingCharacters(in: .whitespacesAndNewlines), endpoint: endpoint) }.buttonStyle(.bordered) }
                        }
                    }.padding(.vertical, 3)
                }
            }.task { model.loadModels() }
        }.padding(.bottom)
    }
}

private struct ModelDetailCard: View {
    let detail: JSONValue
    private var bytes: ByteCountFormatter { let formatter = ByteCountFormatter(); formatter.allowedUnits = [.useMB, .useGB, .useTB]; formatter.countStyle = .binary; return formatter }
    private func byteText(_ value: JSONValue?) -> String { if case .number(let count) = value { return bytes.string(fromByteCount: Int64(count)) }; return "Unknown" }
    var body: some View {
        if case .object(let fields) = detail {
            VStack(alignment: .leading, spacing: 6) {
                HStack { Text(fields["path"]?.displayText ?? "Model").font(.headline); Spacer(); Text((fields["status"] ?? .string("unknown")).displayText.uppercased()).font(.caption.monospaced()) }
                if fields["ok"] == .bool(false) { Text(fields["error"]?.displayText ?? "Incompatible model folder").foregroundStyle(.red) }
                else {
                    LabeledContent("Architecture", value: fields["architecture"]?.displayText ?? "Unknown")
                    LabeledContent("Execution", value: fields["mode"]?.displayText.replacingOccurrences(of: "_", with: " ").capitalized ?? "Unknown")
                    LabeledContent("Weights", value: byteText(fields["weightBytes"]))
                    LabeledContent("Memory fit", value: fields["memoryFit"] == .bool(true) ? "Fits resident" : "Streams from disk")
                    LabeledContent("Context", value: fields["contextLength"]?.displayText ?? "Unknown")
                    LabeledContent("Quantization", value: fields["quantization"]?.displayText ?? "Unknown")
                }
            }.padding(12).background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
        }
    }
}

private struct DownloadsView: View { @ObservedObject var model: WorkbenchViewModel; var body: some View { VStack(alignment: .leading) { Text("Downloads").font(.largeTitle.weight(.semibold)); if model.downloads.isEmpty { ContentUnavailableView("No downloads", systemImage: "arrow.down.circle", description: Text("Hugging Face downloads will appear here.")) } else { List(model.downloads.indices, id: \.self) { index in HStack { if case .object(let row) = model.downloads[index] { VStack(alignment: .leading) { Text(row["repo"]?.displayText ?? "Model download"); Text("\(row["phase"]?.displayText ?? "queued") · \(row["status"]?.displayText ?? "unknown")").font(.caption).foregroundStyle(.secondary) }; Spacer(); if ["queued", "running"].contains(row["status"]?.textValue ?? "") { Button("Cancel") { model.cancelDownload(model.downloads[index]) }.buttonStyle(.bordered) } } else { Text(model.downloads[index].displayText) } } } } }.padding().task { model.loadDownloads() } } }
private struct SessionsView: View {
    @ObservedObject var model: WorkbenchViewModel
    @State private var query = ""
    private var filtered: [JSONValue] {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !needle.isEmpty else { return model.sessions }
        return model.sessions.filter { session in
            [session["title"]?.textValue, session["workspace"]?.textValue, session["id"]?.textValue]
                .compactMap { $0 }.contains { $0.lowercased().contains(needle) }
        }
    }
    var body: some View {
        VStack(alignment: .leading) {
            Text("Sessions").font(.largeTitle.weight(.semibold))
            List(filtered.indices, id: \.self) { index in
                let session = filtered[index]
                Button { model.openSession(session) } label: {
                    if case .object(let row) = session {
                        VStack(alignment: .leading) {
                            Text(row["title"]?.displayText ?? row["id"]?.displayText ?? "Conversation")
                            Text(row["workspace"]?.displayText ?? "No workspace").font(.caption).foregroundStyle(.secondary)
                        }
                    } else { Text(session.displayText) }
                }
                .buttonStyle(.plain)
                .contextMenu { Button("Delete Conversation", role: .destructive) { model.deleteSession(session) } }
            }
            .searchable(text: $query, prompt: "Search conversations")
        }.padding()
    }
}
private struct SettingsView: View {
    @ObservedObject var model: WorkbenchViewModel
    var body: some View {
        Form {
            Section("Workspace") {
                HStack { TextField("Workspace folder", text: $model.workspacePath); Button("Choose…") { chooseDirectory { url, bookmark in model.chooseWorkspace(url, bookmark: bookmark) } }; Button("Use", action: model.selectWorkspace).buttonStyle(.bordered) }
                Text(model.snapshot.workspace ?? "No workspace selected").font(.caption).foregroundStyle(.secondary)
                Picker("Trust", selection: Binding(get: { model.snapshot.trustMode }, set: { model.setTrust($0) })) { Text("Ask — confirm mutations").tag("ask"); Text("Auto — allow safe workspace changes").tag("auto") }
                Text("Ask previews writes, edits, and shell commands. Auto permits normal operations inside this workspace; protected, external, destructive, and sensitive actions still require approval.").font(.caption).foregroundStyle(.secondary)
            }
            Section("Model storage") {
                HStack { TextField("External model library folder", text: $model.modelLibraryPath); Button("Choose…") { chooseDirectory { url, bookmark in model.chooseModelLibrary(url, bookmark: bookmark) } } }
                Button("Move existing model library", action: model.moveModelLibrary).buttonStyle(.bordered)
                if !model.modelLibraryStatus.isEmpty { Text(model.modelLibraryStatus).font(.caption).foregroundStyle(.secondary) }
                Text("Removing LightLX never deletes this external folder.").font(.caption).foregroundStyle(.secondary)
            }
            Section("Inference") {
                Slider(value: $model.temperature, in: 0...2, step: 0.05) { Text("Temperature") } minimumValueLabel: { Text("0") } maximumValueLabel: { Text("2") }
                    .onChange(of: model.temperature) { _, _ in model.scheduleAutoSaveSettings() }
                LabeledContent("Temperature", value: model.temperature.formatted(.number.precision(.fractionLength(2))))
                Stepper("Reply cap: \(model.agentMaxTokens == 0 ? "Automatic" : model.agentMaxTokens.formatted())", value: $model.agentMaxTokens, in: 0...131_072, step: 512)
                    .onChange(of: model.agentMaxTokens) { _, _ in model.scheduleAutoSaveSettings() }
            }
            Section("Brain") {
                Toggle("Enable idle brain processing", isOn: $model.brainEnabled)
                    .onChange(of: model.brainEnabled) { _, _ in model.scheduleAutoSaveSettings() }
                Stepper("Idle delay: \(model.brainIdleSeconds) seconds", value: $model.brainIdleSeconds, in: 60...86_400, step: 60)
                    .onChange(of: model.brainIdleSeconds) { _, _ in model.scheduleAutoSaveSettings() }
            }
            Section("MCP") {
                Text("Servers are read from the LightLX MCP configuration and scoped to the active workspace.").font(.caption).foregroundStyle(.secondary)
                Button("Save settings and reload MCP") { model.saveSettings(reloadMCP: true) }.buttonStyle(.bordered)
            }
            Section("Appearance") { Toggle("Activity inspector", isOn: Binding(get: { model.snapshot.inspectorVisible }, set: { model.setInspectorVisible($0) })) }
            Section("Advanced") {
                Button("Save settings") { model.saveSettings() }.buttonStyle(.borderedProminent)
                if !model.settingsStatus.isEmpty { Text(model.settingsStatus).font(.caption).foregroundStyle(.secondary) }
            }
        }.formStyle(.grouped).padding()
    }
}

@MainActor private func chooseDirectory(_ completion: @escaping (URL, Data?) -> Void) {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.allowsMultipleSelection = false
    panel.canCreateDirectories = true
    guard panel.runModal() == .OK, let url = panel.url else { return }
    let bookmark = try? url.bookmarkData(options: [.withSecurityScope], includingResourceValuesForKeys: nil, relativeTo: nil)
    completion(url, bookmark)
}
private extension JSONValue { var displayText: String { switch self { case .null: return "—"; case .bool(let v): return String(v); case .number(let v): return String(v); case .string(let v): return v; case .array(let v): return v.map(\.displayText).joined(separator: ", "); case .object(let v): return v.map { "\($0.key): \($0.value.displayText)" }.joined(separator: ", ") } } }
