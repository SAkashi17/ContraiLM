import Foundation

// 標準探索で親ごとの LM 上位 16 件から正解が消えた瞬間を、同じ親と次トークン分布で再採点する。
// 本計測とは別ビルド。記録するのは順位と差だけで、正解の読みを探索に渡さない。
var snapshots: [(live: [H], next: [[Float]])] = []

struct Loss: Encodable {
    let dataset: String
    let number: Int
    let early: Bool
    let stage: String
    let step: Int
}

struct Audit: Encodable {
    let dataset: String
    let number, step, lmRank, jointRank: Int
    let gapToBeam, gapToFirst: Double
}

func audit(_ reader: SentenceReader, folder: URL) throws {
    let settings = Settings.standard
    let enc = GestureEncoder(weights: reader.weights)
    var records: [Audit] = []
    var losses: [Loss] = []
    let sep = Array("\u{EE01}".utf8)
    for group in ["golden_real", "short_all"] {
        let inputs = try JSONDecoder().decode([Input].self, from: Data(contentsOf: URL(fileURLWithPath: "work/\(group).json")))
        let results = try JSONDecoder().decode([Sample].self, from: Data(contentsOf: folder.appendingPathComponent(group + ".json")))
        for item in results where item.before == 0 {
            let x = inputs[item.number - 1]
            trace.removeAll()
            snapshots.removeAll()
            var mode = settings
            mode.earlyTrajectory = item.early
            let candidates = try reader.read(x.strokes, settings: mode)
            let gold = x.reading.applyingTransform(.hiraganaToKatakana, reverse: false)!
            let target = Array(gold.utf8) + sep
            let stage = elimination(gold, early: item.early)
            precondition(stage.kind != "present" && ((candidates.firstIndex { $0.reading == gold } ?? -1) + 1) == item.rank)
            losses.append(Loss(dataset: group, number: item.number, early: item.early, stage: stage.kind, step: stage.step))
            guard stage.kind == "lm" else { continue }
            let j = stage.step - 1
            let (parents, next) = snapshots[j]
            let guide = CTCGuide(enc(x.strokes.map(reader.features)))
            var best = -Double.infinity, lmRank = 0
            var scores: [Double] = []
            for (i, h) in parents.enumerated() {
                for (t, p) in next[i].enumerated() {
                    let ends = Int32(t) == reader.weights.eos
                    let bytes = ends ? h.bytes : h.bytes + reader.vocabulary[t]
                    let (reading, _, separated) = SentenceReader.split(bytes)
                    let done = ends || separated
                    let total = h.score + Double(p) + settings.alpha * guide.score(reading, isComplete: done)
                    scores.append(total)
                    if total > best && (done ? reading == gold : target.starts(with: bytes)) {
                        best = total
                        lmRank = 1 + next[i].indices.filter { next[i][$0] > p || (next[i][$0] == p && $0 < t) }.count
                    }
                }
            }
            scores.sort(by: >)
            print(group, item.number, "LM", lmRank, "step", j+1)
            precondition(best.isFinite && lmRank > settings.beams)
            var found = trace[j].found
            reader.includeContinuations(&found, live: parents, next: next, start: [], guide: guide, settings: settings)
            let kept = SentenceReader.best(settings.beams, of: found, by: \.total)
            precondition(kept.map(\.total) == Array(scores.prefix(settings.beams)))
            let result = Audit(dataset: group, number: item.number, step: j+1, lmRank: lmRank,
                               jointRank: 1 + scores.prefix { $0 > best }.count,
                               gapToBeam: scores[settings.beams-1] - best, gapToFirst: scores[0] - best)
            print(result)
            records.append(result)
        }
    }
    try JSONEncoder().encode(losses).write(to: folder.appendingPathComponent("losses.json"), options: .withoutOverwriting)
    try JSONEncoder().encode(records).write(to: folder.appendingPathComponent("audit.json"), options: .withoutOverwriting)
}
