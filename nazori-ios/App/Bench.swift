#if DEBUG
import Foundation
import os
import UIKit

/// 開発用：CPU の数と GPU で、1 文にかかる時間とメモリを測る。画面は使わない。
///   xcrun devicectl device process launch --console --device <ID> dev.nazori.NazoriInput --bench gpu64（cpu6、cpu2、gpu64k など。1 つずつ）
/// 線は合成したもの（bench.json）。モデルは、中に入っているキーボードのものを使う。
enum Bench {
    private struct Item: Decodable { let reading: String; let strokes: [[[Double]]] }

    static func runIfAsked() {
        guard ProcessInfo.processInfo.arguments.contains("--bench") else { return }
        setvbuf(stdout, nil, _IOLBF, 0)
        UIApplication.shared.isIdleTimerDisabled = true
        // 起動の途中で長く計算すると、iOS に止められるので、裏で動かす
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 2) {
            do { try run() } catch { print("失敗", error); exit(1) }
            exit(0)
        }
    }

    private static func run() throws {
        let keyboard = Bundle.main.builtInPlugInsURL!.appendingPathComponent("NazoriKeyboard.appex")
        let items = try JSONDecoder().decode([Item].self, from: Data(contentsOf: Bundle.main.url(forResource: "bench", withExtension: "json")!))
        if ProcessInfo.processInfo.arguments.contains("lexicon") {
            try compareLexicon(items, keyboard: keyboard, draft: ProcessInfo.processInfo.arguments.contains("draft"))
            return
        }
        var answers: [String] = []
        let all: [String: LanguageModel.Processor] = ["cpu6": .cpu(threads: 6), "cpu2": .cpu(threads: 2), "gpu64": .gpu(batch: 64, compact: false), "gpu64k": .gpu(batch: 64, compact: true), "gpu16k": .gpu(batch: 16, compact: true)]
        // メモリの最大は、1 回の起動で 1 通りだけ測る
        for name in ProcessInfo.processInfo.arguments.drop(while: { $0 != "--bench" }).dropFirst() {
            guard let p = all[name] else { continue }
            let before = footprint().now
            for m in ProcessInfo.processInfo.arguments.contains("small") ? [384] : [512] {
            var wide = SentenceReader.Settings.standard          // 「b16」などで、候補の幅を変えて測る
            if let b = ProcessInfo.processInfo.arguments.first(where: { $0.hasPrefix("b") && Int($0.dropFirst()) != nil }) { wide.beams = Int(b.dropFirst())! }
            let reader = try SentenceReader(weights: keyboard.appendingPathComponent("reader.bin"), vocabulary: keyboard.appendingPathComponent("vocab.bin"),
                                            model: keyboard.appendingPathComponent("model.gguf"), largest: wide, memory: m, processor: p)
            func time(_ settings: SentenceReader.Settings) throws -> [Double] {
                try items.map { item in
                    let start = Date()
                    _ = try reader.read(item.strokes, settings: settings)
                    return Date().timeIntervalSince(start)
                }
            }
            let found = try items.map { try reader.read($0.strokes).first?.surface ?? "" }
            if answers.isEmpty { answers = found; print(found) }
            let full = try time(wide), draft = try time(.draft)
            let text = { (v: [Double]) in v.map { String(format: "%.3f", $0) }.joined(separator: " ") }
            print("幅 \(wide.beams) \(p)：CPU と同じ答え \(zip(found, answers).filter(==).count)/\(items.count)、ふつう \(text(full)) ｜ 途中 \(text(draft)) 秒 ｜ メモリ 前 \(String(format: "%.0f", before))、今 \(String(format: "%.0f", footprint().now))、最大 \(String(format: "%.0f", footprint().peak)) MB")
            }
        }
    }

    /// --bench lexicon [draft]。両方とも実際の辞書を読み込み、同じモデルで同じ線を順に再生する。
    private static func compareLexicon(_ items: [Item], keyboard: URL, draft: Bool) throws {
        let reader = try SentenceReader(weights: keyboard.appendingPathComponent("reader.bin"),
                                        vocabulary: keyboard.appendingPathComponent("vocab.bin"),
                                        model: keyboard.appendingPathComponent("model.gguf"),
                                        lexicon: keyboard.appendingPathComponent("lexicon.bin"),
                                        processor: .gpu(batch: 64, compact: false))
        let baseline: SentenceReader.Settings = draft ? .draft : .standard
        let fast = SentenceReader.Settings.keyboard(isDraft: draft)
        struct Sample {
            let ms: Double
            let searched: Bool
            let candidates: [SentenceReader.Candidate]
        }
        func pass(_ settings: SentenceReader.Settings) throws -> [Sample] {
            try items.map { item in
                let start = DispatchTime.now().uptimeNanoseconds
                let candidates = try reader.read(item.strokes, settings: settings)
                let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                return Sample(ms: ms, searched: reader.lastSearchedLexicon, candidates: candidates)
            }
        }
        // 直前と同じ線だと入力の計算が再利用される。1 文ごとに切り替えず、4 文を一巡してから切り替える。
        let rounds = 10
        print("LEX_BEGIN mode=\(draft ? "draft" : "final") beams=\(fast.beams) gpu=64 rounds=\(rounds) items=\(items.count)")
        _ = try pass(baseline)
        _ = try pass(fast)
        var matched = 0, skipped = 0
        for round in 0..<rounds {
            let fastFirst = !round.isMultiple(of: 2)
            let first = try pass(fastFirst ? fast : baseline)
            let second = try pass(fastFirst ? baseline : fast)
            for i in items.indices {
                let (old, new) = fastFirst ? (second[i], first[i]) : (first[i], second[i])
                guard old.searched, let a = old.candidates.first, let b = new.candidates.first else {
                    throw CocoaError(.fileReadCorruptFile)
                }
                let same = a.reading == b.reading && a.surface == b.surface
                let same3 = old.candidates.prefix(3).elementsEqual(new.candidates.prefix(3)) {
                    $0.reading == $1.reading && $0.surface == $1.surface
                }
                if same { matched += 1 }
                if !new.searched { skipped += 1 }
                print("LEX round=\(round + 1) item=\(i + 1) kana=\(items[i].reading.count) predicted=\(b.reading.count)" +
                      " old=\(String(format: "%.3f", old.ms)) fast=\(String(format: "%.3f", new.ms))" +
                      " skipped=\(new.searched ? 0 : 1) same=\(same ? 1 : 0) same3=\(same3 ? 1 : 0)")
            }
        }
        print("LEX_END matched=\(matched) skipped=\(skipped) peakMiB=\(String(format: "%.1f", footprint().peak))")
    }

    private static func footprint() -> (now: Double, peak: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        _ = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) } }
        return (Double(info.phys_footprint) / 1_048_576, Double(info.ledger_phys_footprint_peak) / 1_048_576)
    }
}
#endif
