import AppKit
import SwiftUI

struct RichMessageView: View {
    let text: String
    let role: String

    var body: some View {
        let parsed = Self.splitReasoning(text)
        VStack(alignment: .leading, spacing: 8) {
            if let reasoning = parsed.reasoning, !reasoning.isEmpty {
                DisclosureGroup("Reasoning") {
                    Text(reasoning)
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.top, 4)
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            }
            if !parsed.answer.isEmpty {
                let blocks = Self.parseBlocks(parsed.answer)
                ForEach(blocks.indices, id: \.self) { index in
                    switch blocks[index] {
                    case .prose(let content):
                        MarkdownTextView(text: content)
                    case .code(let language, let code):
                        CodeBlockView(language: language, code: code)
                    }
                }
            } else if parsed.reasoning == nil {
                Text(text).textSelection(.enabled)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private enum Block {
        case prose(String)
        case code(language: String, code: String)
    }

    private static func splitReasoning(_ raw: String) -> (reasoning: String?, answer: String) {
        guard let openRange = raw.range(of: "<think>") else {
            return (nil, raw)
        }
        let before = String(raw[..<openRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
        let afterOpen = raw[openRange.upperBound...]
        if let closeRange = afterOpen.range(of: "</think>") {
            let thinkBody = String(afterOpen[..<closeRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            let tail = String(afterOpen[closeRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            let answer = [before, tail].filter { !$0.isEmpty }.joined(separator: "\n\n")
            return (thinkBody, answer)
        }
        // Streaming in-flight <think> block without closing tag yet
        let thinkBody = String(afterOpen).trimmingCharacters(in: .whitespacesAndNewlines)
        return (thinkBody, before)
    }

    private static func parseBlocks(_ raw: String) -> [Block] {
        var blocks: [Block] = []
        var proseLines: [String] = []
        var codeLines: [String] = []
        var inCode = false
        var codeLang = ""

        func flushProse() {
            let text = proseLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty { blocks.append(.prose(text)) }
            proseLines.removeAll()
        }

        func flushCode() {
            blocks.append(.code(language: codeLang, code: codeLines.joined(separator: "\n")))
            codeLines.removeAll()
            codeLang = ""
        }

        for line in raw.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if inCode {
                    flushCode()
                    inCode = false
                } else {
                    flushProse()
                    codeLang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                    inCode = true
                }
            } else if inCode {
                codeLines.append(line)
            } else {
                proseLines.append(line)
            }
        }
        if inCode { flushCode() } else { flushProse() }
        return blocks
    }
}

private struct MarkdownTextView: View {
    let text: String

    var body: some View {
        let paragraphs = text.components(separatedBy: "\n\n")
        VStack(alignment: .leading, spacing: 6) {
            ForEach(paragraphs.indices, id: \.self) { idx in
                let para = paragraphs[idx]
                if let attributed = try? AttributedString(
                    markdown: para,
                    options: AttributedString.MarkdownParsingOptions(
                        interpretedSyntax: .inlineOnlyPreservingWhitespace
                    )
                ) {
                    Text(attributed).textSelection(.enabled)
                } else {
                    Text(para).textSelection(.enabled)
                }
            }
        }
    }
}

private struct CodeBlockView: View {
    let language: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(language.isEmpty ? "code" : language)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                Spacer()
                Button(copied ? "Copied" : "Copy") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(code, forType: .string)
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
                }
                .buttonStyle(.borderless)
                .font(.caption)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(.quaternary)

            ScrollView(.horizontal, showsIndicators: true) {
                Text(code)
                    .font(.system(.callout, design: .monospaced))
                    .textSelection(.enabled)
                    .padding(10)
            }
        }
        .background(Color(nsColor: .textBackgroundColor).opacity(0.6))
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(.separator))
    }
}

struct DiffPreviewView: View {
    let preview: String

    var body: some View {
        let lines = preview.components(separatedBy: "\n")
        ScrollView([.vertical, .horizontal]) {
            VStack(alignment: .leading, spacing: 1) {
                ForEach(lines.indices, id: \.self) { idx in
                    let line = lines[idx]
                    Text(line)
                        .font(.system(.caption, design: .monospaced))
                        .foregroundStyle(color(for: line))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding(8)
        }
        .frame(maxHeight: 220)
        .background(Color(nsColor: .textBackgroundColor).opacity(0.7))
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(.separator))
    }

    private func color(for line: String) -> Color {
        if line.hasPrefix("+") && !line.hasPrefix("+++") { return .green }
        if line.hasPrefix("-") && !line.hasPrefix("---") { return .red }
        if line.hasPrefix("@@") { return .blue }
        return .primary
    }
}
