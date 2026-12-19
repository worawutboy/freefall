import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

@Suite struct AppMatcherTests {
    private func app(_ name: String, aliases: [String] = [], running: Bool = false) -> AppMatcher.Candidate {
        .init(display: name, aliases: aliases, path: "/Applications/\(name).app", running: running)
    }

    private var apps: [AppMatcher.Candidate] {
        [app("Short Studio", aliases: ["ShortStudio"], running: true), app("Screenshot"), app("Safari"),
         app("Visual Studio Code", aliases: ["Code"]), app("Xcode"), app("Final Cut Pro")]
    }

    @Test(arguments: [("Shot Studio", "Short Studio"), ("shortstudio", "Short Studio"), ("short  studio", "Short Studio"),
                      ("code", "Visual Studio Code"), ("Safar", "Safari")])
    func autoMatches(query: String, expected: String) {
        #expect(AppMatcher.rank(query, candidates: apps).match?.display == expected, "\(query)")
    }

    @Test func farNameIsNotAutoOpenedButIsListedFirst() {
        let r = AppMatcher.rank("Shotline Studio", candidates: apps)
        #expect(r.match == nil)
        #expect(r.closest.first == "Short Studio")
    }

    @Test func partialTokenCoverIsListedNotOpened() {
        let r = AppMatcher.rank("VS Code", candidates: apps)
        #expect(r.match == nil && r.closest.contains("Visual Studio Code"))
    }

    @Test func shortQueryNeverMatches() {
        #expect(AppMatcher.rank("ab", candidates: apps) == .init(match: nil, closest: []))
    }

    @Test func equallyCloseAppsAreListedNotOpened() {
        let two = [app("Note Pad"), app("Note Pal")]
        let r = AppMatcher.rank("Note Pas", candidates: two)
        #expect(r.match == nil && Set(r.closest) == ["Note Pad", "Note Pal"])
    }

    @Test func aRunningAppBreaksATie() {
        let two = [app("Note Pad"), app("Note Pal", running: true)]
        #expect(AppMatcher.rank("Note Pas", candidates: two).match?.display == "Note Pal")
    }

    @Test func closestListIsCapped() {
        let many = (1...9).map { app("Studio \($0)") }
        #expect(AppMatcher.rank("Studio", candidates: many).closest.count == AppMatcher.maxClosest)
    }

    @Test func notFoundCarriesTheClosestNames() {
        let ex = Executor(mode: .dryRun, poster: RecordingPoster())
        ex.resolveOpen = { _ in nil }
        ex.closestApps = { _ in ["Short Studio", "Screenshot"] }
        let out = ex.execute(.open(target: "Shotline Studio"), mapping: nil)
        #expect(!out.ok && out.error == "open_not_found: closest: Short Studio, Screenshot")
        ex.closestApps = { _ in [] }
        #expect(ex.execute(.open(target: "Nope"), mapping: nil).error == "open_not_found")
    }
}
