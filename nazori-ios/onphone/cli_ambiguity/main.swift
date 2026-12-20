import Foundation

struct Sample: Decodable {
    let id: String
    let strokes: [[[Double]]]
}
struct Record: Encodable {
    let id: String
    let cands, before: [[String]]
}

let a = CommandLine.arguments
precondition(a.count == 6, "measure モデル 入力.json 出力.json CTC重み time|notime")
let dir = URL(fileURLWithPath: a[1])
let data = try JSONDecoder().decode([Sample].self, from: Data(contentsOf: URL(fileURLWithPath: a[2])))
var settings = SentenceReader.Settings.standard
settings.alpha = Double(a[4])!
precondition(["time","notime"].contains(a[5]))
let removeTime = a[5] == "notime"
let reader = try SentenceReader(weights: dir.appendingPathComponent("reader.bin"), vocabulary: dir.appendingPathComponent("vocab.bin"),
    model: dir.appendingPathComponent("model.gguf"), lexicon: URL(fileURLWithPath: "../Model/lexicon.bin"),
    processor: ProcessInfo.processInfo.environment["GPU"] != nil ? .gpu(batch: 64, compact: false) : .cpu(threads: 4))

let rows = try data.map { sample -> Record in
    let found = try reader.read(sample.strokes, settings: settings)
    return Record(id: sample.id, cands: found.map { [$0.reading, $0.surface] },
                  before: reader.beforeDictionary.map { [$0.reading, $0.surface] })
}
try JSONEncoder().encode(rows).write(to: URL(fileURLWithPath: a[3]), options: .atomic)
print(a[3], rows.count)
