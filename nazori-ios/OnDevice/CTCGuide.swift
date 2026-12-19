import Foundation

/// 読み（かな）の出だし・全体が、なぞった線にどれだけ合っているかを、読み取り部の答え（CTC）から計算する。`decode.py` の CTCGuide を書き直したもの。
/// 出だしの確率は、音声認識の CTC／attention 併用の探し方と同じ計算。
final class CTCGuide {
    static let unreadable = -1e3                    // ローマ字に直せない読みの点数
    private static let gap = -30.0                  // 線と線の間に入れる「空白だけ」のフレームの、空白以外の対数確率
    private static let keptAncestors = 5

    /// ローマ字の出だし 1 つぶん。途中の計算（forward）は大きいので、使い終わったら捨て、要るときに親から作り直す。
    private final class Node {
        unowned let parent: Node?
        let symbol: Int
        var children: [UInt8: Node] = [:]
        var forward: (text: [Double], blank: [Double])?
        var prefixScore: Double?

        init(parent: Node?, symbol: Int) {
            self.parent = parent
            self.symbol = symbol
        }
    }

    private let frames: Int
    private let logProbs: [Double]                  // (フレーム数 × 28)
    private let cumulative: [[Double]]              // 文字ごとの、対数確率の足し算（先頭は 0）
    private let root = Node(parent: nil, symbol: 0)
    private var loaded: [Node] = []

    init(_ strokes: [GestureEncoder.Output]) {
        let v = GestureEncoder.classes
        var rows: [Double] = []
        for (i, s) in strokes.enumerated() {
            if i > 0 { rows += (0..<v).map { $0 == 0 ? 0 : Self.gap } }
            rows += s.logProbs.map(Double.init)
        }
        let frames = rows.count / v
        self.frames = frames
        logProbs = rows
        cumulative = (0..<v).map { c in
            var sum = 0.0
            return [0] + (0..<frames).map { sum += rows[$0 * v + c]; return sum }
        }
        root.forward = ([Double](repeating: -.infinity, count: frames + 1), cumulative[0])
        root.prefixScore = 0
    }

    /// 認める綴り：ヘボン式と訓令式、それぞれに「ん」の n の数が 3 通り（重なる n は、止まらずになぞることが多い）。
    private func spellings(_ kana: String, isComplete: Bool) -> [Romaji.Spelling] {
        var out: [Romaji.Spelling] = []
        for style in Romaji.Style.allCases {
            for n in Romaji.Nasal.allCases {
                guard let s = isComplete ? Romaji.full(kana, style, n) : Romaji.safePrefix(kana, style, n) else { return [] }
                if !out.contains(s) { out.append(s) }
                if !kana.contains("ン") { break }
            }
        }
        return out
    }

    func score(_ kana: String, isComplete: Bool) -> Double {
        spellings(kana, isComplete: isComplete).map { isComplete ? fullScore($0) : prefixScore($0) }.max().map { max($0, Self.unreadable) } ?? Self.unreadable
    }

    // Float の対数確率は各フレームで総和がわずかに 1 を超える場合がある。
    // すべての後続フレームの増分を上から抑え、丸めで境界の候補を落とさない。
    private lazy var massSlack: Double = {
        let v = GestureEncoder.classes
        var slack = 1e-6
        for t in 0..<frames {
            var mass = 0.0
            for j in 0..<v { mass += exp(logProbs[t * v + j]) }
            slack += max(0, log(mass))
        }
        return slack
    }()

    /// 続きの読みが取れる軌跡点の上限。確定した綴りで始まる全経路の確率を使う。
    func continuationBound(_ kana: String) -> Double {
        var best = Self.unreadable
        for style in Romaji.Style.allCases {
            for n in Romaji.Nasal.allCases {
                guard let s = Romaji.fixedPart(kana, style, n) else { return massSlack }
                best = max(best, prefixScore(s))
                if !kana.contains("ン") && !kana.contains("ん") { break }
            }
        }
        return best + massSlack
    }

    /// ちょうどこの綴りになぞった、という点。
    func fullScore(_ s: Romaji.Spelling) -> Double {
        let f = forward(node(for: s))
        return logAdd(f.text[frames], f.blank[frames])
    }

    /// この綴りで始まる、という点。
    func prefixScore(_ s: Romaji.Spelling) -> Double { prefixScore(node(for: s)) }

    /// 生き残った読みの近くだけを残して、途中の計算を捨てる。
    func keepOnly(_ readings: [String]) {
        var kept = Set<ObjectIdentifier>()
        for kana in readings {
            for s in spellings(kana, isComplete: false) {
                var node: Node? = node(for: s)
                for _ in 0...Self.keptAncestors {
                    guard let n = node else { break }
                    kept.insert(ObjectIdentifier(n))
                    node = n.parent
                }
            }
        }
        loaded.removeAll { n in
            if kept.contains(ObjectIdentifier(n)) { return false }
            n.forward = nil
            return true
        }
    }

    private func node(for spelling: Romaji.Spelling) -> Node {
        var node = root
        for c in spelling {
            if let next = node.children[c] {
                node = next
            } else {
                let next = Node(parent: node, symbol: c == UInt8(ascii: "-") ? 27 : Int(c - UInt8(ascii: "a")) + 1)
                node.children[c] = next
                node = next
            }
        }
        return node
    }

    private func prefixScore(_ node: Node) -> Double {
        if let s = node.prefixScore { return s }
        let phi = reachable(node)
        let v = GestureEncoder.classes
        var top = -Double.infinity
        for t in 0..<frames { top = max(top, phi[t] + logProbs[t * v + node.symbol]) }
        var sum = 0.0
        if top.isFinite { for t in 0..<frames { sum += exp(phi[t] + logProbs[t * v + node.symbol] - top) } }
        let s = top.isFinite ? top + log(sum) : -.infinity
        node.prefixScore = s
        return s
    }

    /// 親まで出し終えて、次にこの文字を出してよい確率（時刻ごと）。同じ文字が続くときは、間に空白が要る。
    private func reachable(_ node: Node) -> [Double] {
        let f = forward(node.parent!)
        return node.parent!.symbol == node.symbol ? f.blank : zip(f.text, f.blank).map(logAdd)
    }

    private func forward(_ node: Node) -> (text: [Double], blank: [Double]) {
        if let f = node.forward { return f }
        let phi = reachable(node), c = cumulative[node.symbol], b = cumulative[0]
        var text = [Double](repeating: -.infinity, count: frames + 1), blank = text
        var sum = -Double.infinity
        for t in 1...frames {
            sum = logAdd(sum, phi[t - 1] - c[t - 1])
            text[t] = c[t] + sum
        }
        sum = -.infinity
        for t in 1...frames {
            sum = logAdd(sum, text[t - 1] - b[t - 1])
            blank[t] = b[t] + sum
        }
        node.forward = (text, blank)
        loaded.append(node)
        return (text, blank)
    }
}

private func logAdd(_ a: Double, _ b: Double) -> Double {
    let (hi, lo) = a > b ? (a, b) : (b, a)
    return lo == -.infinity ? hi : hi + log1p(exp(lo - hi))
}
