import AppKit
import Foundation
import FreefallCore

/// Close-name matching for `open "Name"`, used only after every exact rule
/// (paths, running app, ApplicationNames) has failed. The model hears app
/// names through speech, so "Shot Studio" must still reach "Short Studio".
enum AppMatcher {
    struct Candidate: Equatable {
        /// The name `open` accepts exactly (file name without .app, or a running app's name).
        var display: String
        /// Other names the app answers to.
        var aliases: [String]
        var path: String?
        var running: Bool
    }

    static let minQueryLength = 3
    /// A candidate this similar (or covering every query token) may open by itself.
    static let autoThreshold = 0.8
    /// The best must lead every other candidate by this much, or running must break the tie.
    static let margin = 0.1
    /// Below this a name is not worth suggesting.
    static let listThreshold = 0.4
    static let tokenThreshold = 0.85
    static let maxClosest = 5

    struct Outcome: Equatable {
        var match: Candidate?
        var closest: [String]
    }

    static func fold(_ s: String) -> String {
        var t = s.folding(options: [.diacriticInsensitive, .caseInsensitive], locale: nil).lowercased()
        if t.hasSuffix(".app") { t.removeLast(4) }
        return t
    }

    static func normalise(_ s: String) -> String { String(fold(s).filter { $0.isLetter || $0.isNumber }) }

    static func tokens(_ s: String) -> [String] {
        fold(s).split { !($0.isLetter || $0.isNumber) }.map(String.init)
    }

    static func similarity(_ a: String, _ b: String) -> Double {
        let x = Array(a), y = Array(b)
        let longest = max(x.count, y.count)
        if longest == 0 { return 1 }
        var prev = Array(0...y.count)
        for i in 1...max(x.count, 1) where !x.isEmpty {
            var row = [i]
            for j in 1...max(y.count, 1) where !y.isEmpty {
                row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (x[i - 1] == y[j - 1] ? 0 : 1)))
            }
            prev = row
        }
        return 1 - Double(prev[y.count]) / Double(longest)
    }

    /// Fraction of query tokens that equal, prefix (3+ letters) or closely match a distinct candidate token.
    private static func tokenCoverage(_ query: [String], _ candidate: [String]) -> Double {
        var free = candidate
        var hit = 0
        for q in query {
            let at = free.firstIndex { c in
                c == q || (q.count >= 3 && c.hasPrefix(q)) || similarity(q, c) >= tokenThreshold
            }
            if let at { hit += 1; free.remove(at: at) }
        }
        return query.isEmpty ? 0 : Double(hit) / Double(query.count)
    }

    static func score(_ query: String, _ c: Candidate) -> Double {
        let q = normalise(query), qt = tokens(query)
        return ([c.display] + c.aliases).map { name in
            let sim = similarity(q, normalise(name))
            let cover = tokenCoverage(qt, tokens(name))
            // Every token present is as good as a near-exact spelling; partial cover only earns a listing.
            return max(sim, cover == 1 ? 0.9 : cover * 0.85)
        }.max() ?? 0
    }

    static func rank(_ query: String, candidates: [Candidate]) -> Outcome {
        guard normalise(query).count >= minQueryLength else { return Outcome(match: nil, closest: []) }
        let scored = candidates.map { ($0, score(query, $0)) }.sorted {
            $0.1 != $1.1 ? $0.1 > $1.1 : $0.0.display < $1.0.display
        }
        let closest = scored.filter { $0.1 >= listThreshold }.prefix(maxClosest).map(\.0.display)
        guard let best = scored.first, best.1 >= autoThreshold else { return Outcome(match: nil, closest: closest) }
        let contenders = scored.filter { $0.1 >= best.1 - margin }.map(\.0)
        if contenders.count == 1 { return Outcome(match: best.0, closest: closest) }
        let running = contenders.filter(\.running)
        return Outcome(match: running.count == 1 ? running[0] : nil, closest: closest)
    }

    // MARK: - Real candidates (cached briefly)

    private static let lock = NSLock()
    private nonisolated(unsafe) static var cache: (at: Date, list: [Candidate])?

    static func candidates(home: String = FileManager.default.homeDirectoryForCurrentUser.path) -> [Candidate] {
        lock.lock(); defer { lock.unlock() }
        if let cache, Date().timeIntervalSince(cache.at) < 10 { return cache.list }
        var byPath: [String: Candidate] = [:]
        func add(_ c: Candidate) {
            let key = c.path ?? c.display
            if var old = byPath[key] {
                old.running = old.running || c.running
                old.aliases = Array(Set(old.aliases + c.aliases + [c.display])).filter { $0 != old.display }
                byPath[key] = old
            } else {
                byPath[key] = c
            }
        }
        let fm = FileManager.default
        for dir in OpenTarget.appDirectories(home: home) {
            let urls = (try? fm.contentsOfDirectory(at: URL(fileURLWithPath: dir), includingPropertiesForKeys: nil)) ?? []
            for url in urls where url.pathExtension.lowercased() == "app" {
                let info = Bundle(url: url)?.infoDictionary
                let names = ["CFBundleDisplayName", "CFBundleName"].compactMap { info?[$0] as? String }
                add(Candidate(display: url.deletingPathExtension().lastPathComponent, aliases: names,
                              path: url.path, running: false))
            }
        }
        for app in NSWorkspace.shared.runningApplications where app.activationPolicy == .regular {
            let file = app.bundleURL?.deletingPathExtension().lastPathComponent
            let names = [app.localizedName, app.executableURL?.lastPathComponent].compactMap { $0 }
            guard let display = file ?? names.first else { continue }
            add(Candidate(display: display, aliases: names, path: app.bundleURL?.path, running: true))
        }
        let list = Array(byPath.values)
        cache = (Date(), list)
        return list
    }

    static func resolve(_ name: String) -> OpenTarget? {
        guard let hit = rank(name, candidates: candidates()).match?.path else { return nil }
        return .app(path: hit)
    }

    static func closest(_ name: String) -> [String] { rank(name, candidates: candidates()).closest }

    /// The `open_not_found` text, with the nearest names when there are any.
    static func notFound(_ names: [String]) -> String {
        names.isEmpty ? "open_not_found" : "open_not_found: closest: " + names.joined(separator: ", ")
    }
}
