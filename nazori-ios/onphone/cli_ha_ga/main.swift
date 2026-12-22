// diag_ha_ga.py が一時コピーの SentenceReader に追加する計測。再生中の文や座標を出力しない。
import Foundation

struct Example: Decodable {
    let number, position: Int
    let strokes: [[[Double]]]
    let gold: String
    let candidates: [[String]]
    let points: [Double]
}

typealias Row = [String: Any]
typealias H = SentenceReader.Hypothesis

final class Probe {
    var gold = "", top = ""
    var parentLimit = Int.max
    var position = 0
    var history: [Row] = []
    var components: [String: Row] = [:]

    func step(_ step: Int, _ found: [H], _ kept: [H], _ live: [H], _ done: [H], _ settings: SentenceReader.Settings) {
        // かなの途中の不完全な UTF-8 も含め、正解につながる全てのトークン分割を追う。
        let target = Array(gold.utf8) + Array("\u{EE01}".utf8)
        func matches(_ h: H) -> Bool { h.isComplete ? h.reading == gold : target.starts(with: h.bytes) }
        guard let first = kept.first else { return }
        let possible = found.filter(matches)
        guard !possible.isEmpty || done.contains(where: matches) || history.isEmpty ||
              (history.last?["live"] as? Int ?? 0) > 0 else { return }
        var info: Row = ["step": step + 1, "found": possible.count, "kept": kept.filter(matches).count,
                         "live": live.filter(matches).count, "done": done.filter(matches).count]
        if let h = possible.max(by: { $0.total < $1.total }) {
            info["chars"] = h.reading.count
            info["rank"] = 1 + found.filter { $0.total > h.total }.count
            info["gap"] = first.total - h.total
            info["lmGap"] = first.score - h.score
            info["ctcWeightedGap"] = (first.total - first.score) - (h.total - h.score)
            info["completed"] = h.isComplete
            info["leaderChars"] = first.reading.count
            info["leaderOnWrongPath"] = top.hasPrefix(first.reading)
        }
        history.append(info)
    }

    func record(_ readings: [H], _ surfaces: [(text: String, score: Double)], _ guide: CTCGuide,
                _ vocabulary: [[UInt8]], _ settings: SentenceReader.Settings) {
        for (i, h) in readings.enumerated() where h.reading == gold || h.reading == top {
            let ctc = guide.score(h.reading, isComplete: h.isComplete)
            precondition(h.isComplete && abs(h.total - h.score - settings.alpha * ctc) < 1e-6)
            var row: Row = ["readingRank": i+1, "ctc": ctc, "weighted": settings.alpha * ctc,
                            "lm": h.score, "reading": h.total, "surface": surfaces[i].score]
            // 言語モデルの加点を、対象かなを含むトークンの前・中・後に分ける。
            let start = String(h.reading.prefix(position-1)).utf8.count
            let end = String(h.reading.prefix(position)).utf8.count
            var offset = 0, before = 0.0, during = 0.0, firstByte = -1, lastByte = -1
            for (token, score) in zip(h.tokens, h.lmSteps) {
                let next = offset + vocabulary[Int(token)].count
                if next <= start { before += score }
                else if offset < end {
                    during += score
                    if firstByte == -1 { firstByte = offset }
                    lastByte = next
                }
                offset = next
            }
            row["exactKana"] = firstByte == start && lastByte == end
            row["before"] = before
            row["during"] = during
            row["after"] = h.score - before - during
            components[h.reading] = row
        }
    }

    func decode(_ reader: SentenceReader, _ x: Example, settings: SentenceReader.Settings,
                verify: Bool = false, forced: Bool = false) throws -> Row {
        gold = x.gold
        top = x.candidates[0][0]
        position = x.position
        history = []
        components = [:]
        let kept = forced ? SentenceReader.Kept(reading: gold + "\u{EE01}", surface: "") : nil
        let list = try reader.read(features: x.strokes.map(reader.features), keeping: kept, settings: settings)
        var output: Row = ["alpha": settings.alpha, "margin": settings.margin, "beams": settings.beams,
                           "perParent": min(settings.beams, parentLimit),
                           "readings": settings.readings, "forced": forced,
                           "goldRank": (list.firstIndex { $0.reading == gold } ?? -1) + 1,
                           "wrongRank": (list.firstIndex { $0.reading == top } ?? -1) + 1]
        for (key, name) in [(gold, "gold"), (top, "wrong")] {
            guard var parts = components[key], let c = list.first(where: { $0.reading == key }),
                  let reading = parts["reading"] as? Double else { continue }
            parts["lexicon"] = c.readingScore - reading
            parts["total"] = c.totalScore
            output[name] = parts
        }
        if verify {
            output["sameCandidates"] = list.map { [$0.reading, $0.surface] } == x.candidates && list.count == x.points.count
            output["maxDifference"] = zip(list, x.points).map { abs($0.totalScore - $1) }.max() ?? 1e9
            output["history"] = history
        }
        return output
    }
}

let probe = Probe()
let args = CommandLine.arguments
let model = URL(fileURLWithPath: args[1])
let reader = try SentenceReader(weights: model.appendingPathComponent("reader.bin"),
    vocabulary: model.appendingPathComponent("vocab.bin"), model: model.appendingPathComponent("model.gguf"),
    lexicon: URL(fileURLWithPath: args[2]), largest: .standard, memory: 512, processor: .gpu(batch: 64, compact: false))
let inputs = try JSONDecoder().decode([Example].self, from: FileHandle.standardInput.readDataToEndOfFile())
var results = [Row]()
for x in inputs {
    if args.dropFirst(3).first == "--fixed-pair" {
        // 追加学習後は候補が変わるため、学習前の同じ 2 通りを各モデルで最後まで採点する。
        let other = Example(number: x.number, position: x.position, strokes: x.strokes,
                            gold: x.candidates[0][0], candidates: [[x.gold]], points: [])
        // 両方とも同じ軌跡を再利用した状態で推論し、初回の一括処理との丸めの差を防ぐ。
        _ = try probe.decode(reader, x, settings: .standard, forced: true)
        let correct = try probe.decode(reader, x, settings: .standard, forced: true)
        let wrong = try probe.decode(reader, other, settings: .standard, forced: true)
        results.append(["number": x.number, "correct": correct["gold"]!, "wrong": wrong["gold"]!])
        continue
    }
    let normal = try probe.decode(reader, x, settings: .standard, verify: true)
    var row: Row = ["number": x.number, "position": x.position, "length": x.gold.count,
                    "intended": String(x.gold.dropFirst(x.position-1).prefix(1)),
                    "normal": normal, "sameCandidates": normal["sameCandidates"]!, "maxDifference": normal["maxDifference"]!]
    if normal["gold"] == nil {
        var wider = SentenceReader.Settings.standard
        wider.margin = 12
        let relaxed = try probe.decode(reader, x, settings: wider)
        row["relaxed"] = relaxed
        // 同じ 4 読みのまま探索幅だけを 32 にする。分岐数は別のモデル実体で確保する。
        var beam = SentenceReader.Settings.standard
        beam.beams = 32
        var largest = beam
        largest.beams = 64
        let second = try SentenceReader(weights: model.appendingPathComponent("reader.bin"),
            vocabulary: model.appendingPathComponent("vocab.bin"), model: model.appendingPathComponent("model.gguf"),
            lexicon: URL(fileURLWithPath: args[2]), largest: largest, memory: 512, processor: .gpu(batch: 64, compact: false))
        let wide = try probe.decode(second, x, settings: beam)
        row["wide"] = wide
        row["wideHistory"] = probe.history
        if wide["gold"] == nil {
            // 通常の幅変更は各親から作る候補数も増やす。親当たりの上限だけ元に戻して切り分ける。
            probe.parentLimit = SentenceReader.Settings.standard.beams
            row["moreSurvivors"] = try probe.decode(second, x, settings: beam)
            row["survivorsHistory"] = probe.history
            probe.parentLimit = Int.max
            row["beam64"] = try probe.decode(second, x, settings: largest)
            row["beam64History"] = probe.history
        }
        if relaxed["gold"] == nil && wide["gold"] == nil {
            row["forced"] = try probe.decode(reader, x, settings: .standard, forced: true)
            let reverse = Example(number: x.number, position: x.position, strokes: x.strokes,
                                  gold: x.candidates[0][0], candidates: [[x.gold]], points: [])
            row["forcedWrong"] = try probe.decode(reader, reverse, settings: .standard, forced: true)
        }
    }
    var noCTC = SentenceReader.Settings.standard
    noCTC.alpha = 0
    row["noCTC"] = try probe.decode(reader, x, settings: noCTC)
    results.append(row)
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: results, options: .sortedKeys))
