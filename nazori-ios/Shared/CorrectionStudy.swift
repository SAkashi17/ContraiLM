import Foundation

/// 確定前の同一の誤りを、部分訂正の有無を入れ替えて比較する。自由入力やタッチ位置は記録しない。
struct CorrectionStudy {
    struct Card {
        let first, goal: String
        let available: Bool
        init(_ first: String, _ goal: String, available: Bool = false) {
            self.first = first
            self.goal = goal
            self.available = available
        }
        var candidates: [Reading] {
            (available ? [first, goal] : [first]).map {
                Reading(kana: $0.applyingTransform(.hiraganaToKatakana, reverse: false)!, text: $0)
            }
        }
    }
    static let cards = [
        Card("あめはふる", "あめがふる"),
        Card("ぼくがいく", "ぼくはいく"),
        Card("きて", "きって", available: true),
        Card("かぜはつよい", "かぜがつよい"),
        Card("わたしがねる", "わたしはねる"),
        Card("とり", "とおり", available: true),
    ]
    struct Trial {
        let card: Int
        let assisted: Bool
        var example: Card { cards[card] }
    }
    struct Result {
        let trial: Trial
        let seconds: Double
        let count: Int
        let usedEdit: Bool
        let success: Bool
    }
    enum Action {
        case open, close, undo, delete, confirm
        case key(Character), edit(Int), candidate(Int)
    }

    let schedule: [Trial]
    init(reverse: Bool) {
        // どの例も両条件で1回ずつ。各条件が先になる例を半数ずつにする。
        schedule = [false, true].flatMap { second in
            Self.cards.indices.map { i in
                Trial(card: i, assisted: (i.isMultiple(of: 2) != second) != reverse)
            }
        }
    }
    private(set) var results: [Result] = []
    private(set) var conversion = Conversion()
    private(set) var menu = false
    private(set) var started: TimeInterval?
    private(set) var count = 0
    private var usedEdit = false
    private var remaining = ""
    private var typed = RomajiInput()
    private(set) var typing = false
    var trial: Trial? { schedule.indices.contains(results.count) ? schedule[results.count] : nil }
    var text: String { typing ? remaining + typed.text : conversion.current?.text ?? "" }

    mutating func start(at time: TimeInterval) {
        guard let trial, started == nil else { return }
        conversion.clear()
        let request = conversion.request()
        _ = conversion.receive(.success(trial.example.candidates), seq: request)
        menu = false
        usedEdit = false
        remaining = ""
        typing = false
        typed = RomajiInput()
        count = 0
        started = time
    }

    mutating func interrupt() { started = nil }

    mutating func perform(_ action: Action, at time: TimeInterval) {
        guard let trial, let started, time >= started else { return }
        var finish = false
        switch action {
        case .open:
            guard !menu, !typing, trial.assisted, !conversion.corrections.isEmpty else { return }
            menu = true
        case .close:
            guard menu else { return }
            menu = false
        case .edit(let index):
            let choices = conversion.corrections
            guard menu, choices.indices.contains(index), conversion.preview(choices[index], seq: conversion.seq) else { return }
            usedEdit = true
            menu = false
        case .undo:
            guard !menu, conversion.hasCorrection else { return }
            conversion.undoCorrection()
        case .candidate(let index):
            guard !menu, !typing, conversion.candidates.indices.contains(index) else { return }
            conversion.select(index)
            finish = true
        case .key(let letter):
            guard !menu, letter.isASCII, letter.isLowercase else { return }
            if !typing { remaining = text; typing = true }
            typed.type(letter)
        case .delete:
            guard !menu, !text.isEmpty else { return }
            if !typing { remaining = text; typing = true }
            if typed.isEmpty { remaining.removeLast() } else { typed.deleteLast() }
        case .confirm:
            guard !menu, !text.isEmpty else { return }
            finish = true
        }
        count += 1
        if finish {
            let answer = typing ? remaining + typed.finished : text
            results.append(Result(trial: trial, seconds: time - started, count: count,
                                  usedEdit: usedEdit, success: answer == trial.example.goal))
            self.started = nil
        }
    }
}
