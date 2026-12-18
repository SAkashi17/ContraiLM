import Foundation

/// 読み取り部・つなぎ部の重み（onphone/export.py が書く reader.bin）。
/// ファイルのまま読むので、OS がいつでも捨てて読み直せる（キーボードのメモリの上限に、ほとんど数えられない）。
final class Weights {
    struct Tensor {
        let values: UnsafePointer<Float>
        let shape: [Int]
        var count: Int { shape.reduce(1, *) }
    }

    private struct Header: Decodable {
        struct Entry: Decodable {
            let offset: Int
            let shape: [Int]

            init(from decoder: Decoder) throws {
                var c = try decoder.unkeyedContainer()
                offset = try c.decode(Int.self)
                shape = try c.decode([Int].self)
            }
        }

        let eos: Int32
        let tensors: [String: Entry]
    }

    let eos: Int32
    private let data: NSData
    private let base: UnsafePointer<Float>
    private let entries: [String: Header.Entry]

    init(contentsOf url: URL) throws {
        data = try NSData(contentsOf: url, options: .alwaysMapped)
        let length = Int(data.bytes.loadUnaligned(as: UInt32.self))
        let header = try JSONDecoder().decode(Header.self, from: data.subdata(with: NSRange(location: 4, length: length)))
        eos = header.eos
        entries = header.tensors
        base = (data.bytes + 4 + length).assumingMemoryBound(to: Float.self)
    }

    subscript(_ name: String) -> Tensor {
        guard let e = entries[name] else { fatalError("重みがない: \(name)") }
        return Tensor(values: base + e.offset, shape: e.shape)
    }
}
