import Foundation

/// 全 6,000 トークンを採点した結果と、計算を省いた結果を比較。学習データや開発用の線は使わない。
func testJointSearch(_ reader: SentenceReader) {
    let settings = Settings.standard
    precondition(!settings.earlyTrajectory && !Settings.draft.earlyTrajectory)
    let width = settings.beams
    let vocab = reader.vocabulary
    let sep = Array("\u{EE01}".utf8)
    func token(_ s: String) -> Int32 { reader.numbers[Array(s.utf8)]! }

    func guide(_ keys: String) -> CTCGuide {
        let classes = GestureEncoder.classes
        let symbols = keys.utf8.map { Int($0) - Int(UInt8(ascii: "a")) + 1 }
        var p: [Float] = []
        for c in symbols.flatMap({ [$0, 0] }) {
            for i in 0..<classes { p.append(log(i == c ? 0.999 : 0.001 / Float(classes-1))) }
        }
        return CTCGuide([.init(logProbs: p, embeddings: [])])
    }

    func check(_ prefixes: [[UInt8]], _ keys: String, start: [UInt8] = [], forceGa: Bool = false) {
        let g = guide(keys)
        var seed: [H] = [], all: [H] = [], live: [H] = [], next: [[Float]] = []
        for (index, bytes) in prefixes.enumerated() {
            var h = H()
            h.bytes = bytes
            h.reading = SentenceReader.split(bytes).reading
            h.score = -0.71 * Double(index)
            live.append(h)
            var values = vocab.indices.map { -Float(1 + (1279 * $0 + 11 * index) % 6001) * 0.004 }
            if forceGa {
                values = Array(repeating: -40, count: vocab.count)
                for (j, c) in "ハヒマヘホカキクケコサシスセソタガ".enumerated() {
                    values[Int(token(String(c)))] = -3 - Float(j) / 100
                }
            }
            next.append(values)
            let limit = g.continuationBound(h.reading)
            func extend(_ t: Int32) -> H {
                let end = t == reader.weights.eos
                var c = h
                c.parent = index
                if !end { c.tokens.append(t); c.bytes += vocab[Int(t)] }
                let (reading, _, separated) = SentenceReader.split(c.bytes)
                c.reading = reading
                c.isComplete = end || separated
                c.endsWithoutSeparator = end
                c.score += Double(values[Int(t)])
                let fit = g.score(reading, isComplete: c.isComplete)
                precondition(fit <= limit + 1e-9)
                c.total = c.score + settings.alpha * fit
                return c
            }
            seed += reader.top(width, of: values, after: bytes, start: start).map { extend($0.token) }
            let rest = start.dropFirst(bytes.count)
            for t in vocab.indices {
                if !rest.isEmpty && (Int32(t) == reader.weights.eos || vocab[t].isEmpty || !zip(vocab[t], rest).allSatisfy(==)) { continue }
                all.append(extend(Int32(t)))
            }
        }
        if forceGa { precondition(!seed.contains { $0.reading == "ガ" }) }
        reader.includeContinuations(&seed, live: live, next: next, start: start, guide: g, settings: settings)
        let actual = SentenceReader.best(width, of: seed, by: \.total)
        let expected = SentenceReader.best(width, of: all, by: \.total)
        precondition(actual.count == expected.count)
        for (a, b) in zip(actual, expected) {
            precondition(a.total == b.total && a.parent == b.parent && a.tokens == b.tokens && a.isComplete == b.isComplete)
        }
        if forceGa { precondition(actual.first?.reading == "ガ") }
    }

    check([[]], "ga", forceGa: true)
    check(["キッ", "キテ", "キッテ"].map { Array($0.utf8) }, "kitte")
    check(["ニン", "ニンキ", "ニンギ"].map { Array($0.utf8) }, "ninngyo")
    check(["ッウ", "ンフ", "キョー", "アンナ"].map { Array($0.utf8) }, "annna")
    check([Array("ガ".utf8) + [sep[0]], Array("ガ".utf8) + Array(sep.prefix(2))], "ga")
    check([Array("キ".utf8) + [0xe3, 0x83]], "kite")
    check([Array("カ".utf8)], "kana", start: Array("カナ".utf8))
    check([Array("シ".utf8), Array("ジ".utf8)], "shiya")
    print("全語彙との一致、17 位からの復活、区切り、出だし固定、既定の設定 OK")
}
