import XCTest

final class CorrectionStudyTests: XCTestCase {
    func testBothOrdersAndAllAnswers() {
        for reverse in [false,true] {
            var s = CorrectionStudy(reverse: reverse)
            XCTAssertEqual(s.schedule.count, 12)
            XCTAssertEqual(s.schedule.prefix(6).filter(\.assisted).count, 3)
            let suffixes = [(3, "gafuru"),(3,"haiku"),(0,""),(4,"gatuyoi"),(3,"haneru"),(0,"")]
            for i in s.schedule.indices {
                let trial = s.schedule[i]
                XCTAssertNotEqual(trial.assisted, s.schedule[(i + 6) % 12].assisted)
                s.start(at: 10)
                let (backspaces, keys) = suffixes[trial.card]
                if trial.example.available {
                    s.perform(.candidate(1), at: 14)
                } else if trial.assisted {
                    s.perform(.open, at: 11)
                    s.perform(.edit(0), at: 12)
                    s.perform(.confirm, at: 14)
                } else {
                    s.perform(.open, at: 11)
                    XCTAssertFalse(s.menu)
                    for _ in 0..<backspaces { s.perform(.delete, at: 12) }
                    for k in keys { s.perform(.key(k), at: 13) }
                    s.perform(.confirm, at: 14)
                }
                XCTAssertEqual(s.results.count, i+1)
                XCTAssertEqual(s.results.last?.count, trial.example.available ? 1 : (trial.assisted ? 3 : backspaces + keys.count + 1))
                XCTAssertEqual(s.results.last?.success, true)
                XCTAssertEqual(s.results.last?.seconds, 4)
                XCTAssertEqual(s.results.last?.usedEdit, trial.assisted && !trial.example.available)
            }
            XCTAssertNil(s.trial)
        }
    }

    func testInterruptedAndWrongAnswers() {
        var s = CorrectionStudy(reverse: false)
        s.start(at: 2)
        s.perform(.open, at: 3)
        s.interrupt()
        s.perform(.candidate(0), at: 4)
        XCTAssertTrue(s.results.isEmpty)
        s.start(at: 10)
        XCTAssertFalse(s.menu)
        s.perform(.candidate(0), at: 11)
        s.perform(.confirm, at: 12)
        XCTAssertEqual(s.results.count, 1)
        XCTAssertEqual(s.results.first?.success, false)
        XCTAssertEqual(s.results.first?.seconds, 1)
    }

    func testUndoAndCloseCount() {
        var s = CorrectionStudy(reverse: false)
        s.start(at: 1)
        let original = s.text
        s.perform(.open, at: 2)
        s.perform(.close, at: 3)
        s.perform(.open, at: 4)
        s.perform(.edit(0), at: 5)
        s.perform(.undo, at: 6)
        XCTAssertEqual(s.count, 5)
        XCTAssertEqual(s.text, original)
    }
}
