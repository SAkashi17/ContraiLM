import Foundation

struct Example: Decodable {
    let strokes: [[[Double]]]
    let options: [String]
    let context, speed, group: String
    let pair, trial: Int
    let repeated: Bool
}
struct Test: Encodable {
    let context, speed, group: String
    let pair, trial: Int
    let repeated: Bool
    let lm, ctc: Double
}

let dir = URL(fileURLWithPath: "../Model")
let reader = try SentenceReader(weights: dir.appendingPathComponent("reader.bin"), vocabulary: dir.appendingPathComponent("vocab.bin"),
    model: dir.appendingPathComponent("model.gguf"), processor: ProcessInfo.processInfo.environment["GPU"] != nil ?
    .gpu(batch: 64, compact: false) : .cpu(threads: 4))
let encoder = GestureEncoder(weights: reader.weights)
let input = URL(fileURLWithPath: "work/ambiguity/probes.json")
let cases = try JSONDecoder().decode([Example].self, from: Data(contentsOf: input))

let rows = try cases.map { x -> Test in
    precondition(x.options.count == 2)
    let e = encoder(x.strokes.map(reader.features))
    let guide = CTCGuide(e)
    let lm = try reader.score(x.options.map { (reading: $0, surface: "") }, prefix: reader.prefix(e))
    let ctc = x.options.map { guide.score($0, isComplete: true) }
    precondition(lm.allSatisfy { $0.isFinite && $0 > -1e3 } && ctc.allSatisfy { $0.isFinite && $0 > -1e3 })
    return Test(context: x.context, speed: x.speed, group: x.group, pair: x.pair, trial: x.trial, repeated: x.repeated,
                lm: lm[1] - lm[0], ctc: ctc[1] - ctc[0])
}
try JSONEncoder().encode(rows).write(to: URL(fileURLWithPath: "work/ambiguity/scores.json"), options: .atomic)
print("採点した条件数", rows.count)
