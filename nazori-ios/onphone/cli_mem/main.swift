// どこでメモリが増えるかを見る。 ./mem <重みのフォルダ> <gguf> <dev.json> <記憶>
import Foundation
struct Item: Decodable { let reading: String; let feats: [[Float]] }
func footprint() -> Double { var i = task_vm_info_data_t(), n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size); _ = withUnsafeMutablePointer(to: &i) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) } }; return Double(i.phys_footprint) / 1048576 }
func say(_ s: String) { print("\(s)：\(String(format: "%.1f", footprint())) MB") }
let a = CommandLine.arguments, dir = URL(fileURLWithPath: a[1]); say("はじめ")
let items = try autoreleasepool { try JSONDecoder().decode([Item].self, from: Data(contentsOf: URL(fileURLWithPath: a[3]))) }; say("見本を読んだ")
let w = try Weights(contentsOf: dir.appendingPathComponent("reader.bin")); say("重み"); let enc = GestureEncoder(weights: w); _ = enc(items[0].feats); say("読み取り部を 1 回"); for i in items { _ = enc(i.feats) }; say("読み取り部を 6 回")
var lm: LanguageModel? = try LanguageModel(contentsOf: dir.appendingPathComponent(a[2] + ".gguf"), memory: Int(a[4])!, branches: 25, threads: 4); say("言語モデル")
_ = try lm!.start(with: [Float](repeating: 0.01, count: 768 * 200)); say("線の列 200 個"); let b = lm!.fork([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], replacing: []); for k in 0..<10 { _ = try lm!.extend([Int32](repeating: 300, count: 12), branches: b, position: Int32(200 + k)) }; say("12 本を 10 文字"); lm = nil; say("言語モデルを片づけた")
let r = try SentenceReader(weights: dir.appendingPathComponent("reader.bin"), vocabulary: dir.appendingPathComponent("vocab.bin"), model: dir.appendingPathComponent(a[2] + ".gguf"), memory: Int(a[4])!); say("全部を用意")
for (k, i) in items.enumerated() { let c = try r.read(features: i.feats); say("\(k + 1) 文目（\(i.feats.joined().count / 32) フレーム、読み \(c[0].reading.count) 文字）") }
if a.count > 5 { print("待つ \(getpid())"); sleep(60) }
