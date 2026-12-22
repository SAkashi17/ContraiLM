import Foundation

struct Sample: Decodable {
    let id: String?
    let strokes: [[[Double]]]?
    let feats: [[Float]]?
}
struct Item: Encodable {
    let kana: String
    let total, dict, ctc: Double
    let fromSearch: Bool
}
struct Record: Encodable {
    let id: String
    let items: [Item]
}

let dir = URL(fileURLWithPath: "../Model")
let reader = try SentenceReader(weights: dir.appendingPathComponent("reader.bin"), vocabulary: dir.appendingPathComponent("vocab.bin"),
    model: dir.appendingPathComponent("model.gguf"), lexicon: dir.appendingPathComponent("lexicon.bin"),
    processor: ProcessInfo.processInfo.environment["GPU"] != nil ? .gpu(batch: 64, compact: false) : .cpu(threads: 4))
let enc = GestureEncoder(weights: reader.weights)
let settings = SentenceReader.Settings.standard

for name in CommandLine.arguments.dropFirst() {
    precondition(["short_all","pairs","golden_real","shortdev","additional","dev","sel_syn400"].contains(name))
    let data = try JSONDecoder().decode([Sample].self, from: Data(contentsOf: URL(fileURLWithPath: "work/\(name).json")))
    let rows = try data.enumerated().map { index, row -> Record in
        let f = row.strokes?.map(reader.features) ?? row.feats!
        let candidates = try reader.read(features: f, settings: settings)
        let guide = CTCGuide(enc(f))
        let items = candidates.map { c -> Item in
            let change = reader.bonusesForRead.isEmpty ? 0 :
                reader.bonusesForRead[c.reading].map { $0 * settings.bonusWeight } ?? -settings.unknownWordCost
            return Item(kana: c.reading, total: c.totalScore, dict: change,
                        ctc: guide.score(c.reading, isComplete: true), fromSearch: reader.before.contains(c.reading))
        }
        precondition(!items.isEmpty)
        return Record(id: row.id ?? String(index), items: items)
    }
    try JSONEncoder().encode(rows).write(to: URL(fileURLWithPath: "work/adaptive/\(name).json"), options: .atomic)
    print(name, rows.count)
}
