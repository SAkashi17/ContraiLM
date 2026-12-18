import Foundation

/// モデルを入れるまでの仮の文字。線が通った、いちばん近いキーを順に並べるだけで、読み取りはしない。
/// 途中で通り過ぎたキーも全部出る（例：t から g へなぞると、間の f や h が入ることがある）。
enum PlaceholderText {
    /// 線を細かく区切るときの間隔（キーの単位）。速くなぞって点がまばらでも、間のキーを飛ばさないようにする。
    private static let step = 0.1

    static func text(for strokes: [StrokeRecord]) -> String {
        strokes.map { keys(along: $0.points) }.joined(separator: " ")
    }

    static func keys(along points: [[Double]]) -> String {
        guard var from = points.first else { return "" }
        var out = [nearestKey(x: from[0], y: from[1])]
        for to in points.dropFirst() {
            let n = max(1, Int((hypot(to[0] - from[0], to[1] - from[1]) / step).rounded(.up)))
            for i in 1...n {
                let a = Double(i) / Double(n)
                let key = nearestKey(x: from[0] + (to[0] - from[0]) * a, y: from[1] + (to[1] - from[1]) * a)
                if key != out.last { out.append(key) }
            }
            from = to
        }
        return String(out)
    }

    static func nearestKey(x: Double, y: Double) -> Character {
        let aspect = 1.3                       // 縦の 1 段は、横の 1 キーの約 1.3 倍の長さ
        func distance(_ k: KeyboardGeometry.LetterKey) -> Double { hypot(k.x - x, (k.y - y) * aspect) }
        return KeyboardGeometry.letterKeys.min { distance($0) < distance($1) }!.letter
    }
}
