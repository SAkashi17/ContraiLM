import Foundation

/// 線 → 特徴量。`nazori/llm/feats.py` の featurize と、`onestroke.py` の iphone_to_v1 を書き直したもの。
/// 道のり 0.25 キーごとに、位置（2）・向き（2）・27 キーへの近さ（27）・止まり（1）の 32 個の数。
enum Features {
    static let size = 32
    static let symbols = Array("abcdefghijklmnopqrstuvwxyz-".utf8)
    private static let spacing = 0.25
    private static let maxExtra = 4.0

    /// iPhone の配置の座標 → 学習の配置の座標。2 段目だけ、半キー右にずらす（段の間は、なめらかに）。
    static func toTrainingLayout(_ points: [[Double]]) -> [[Double]] {
        points.map { [$0[0] + 0.5 * min(max(1 - abs($0[1] - 1), 0), 1), $0[1], $0[2]] }
    }

    /// points：[x, y, t]（学習の配置）。keys：27 キーの中心 (x, y) の並び。返すのは (フレーム数 × 32)。
    static func make(_ points: [[Double]], keys: UnsafePointer<Float>) -> [Float] {
        build(points, keys: keys).rows
    }

    /// 特徴量の row 番目のフレームが、線の何秒の所か。
    static func time(ofRow row: Int, in points: [[Double]]) -> Double {
        let times = [Float](repeating: 0, count: 2 * symbols.count).withUnsafeBufferPointer { build(points, keys: $0.baseAddress!).times }
        return times[min(max(row, 0), times.count - 1)]
    }

    private static func build(_ points: [[Double]], keys: UnsafePointer<Float>) -> (rows: [Float], times: [Double]) {
        let t0 = points[0][2]
        let t = points.map { $0[2] - t0 }
        var cum = [0.0]
        for (a, b) in zip(points, points.dropFirst()) { cum.append(cum.last! + hypot(b[0] - a[0], b[1] - a[1])) }
        let total = cum.last!

        // 道のりが増えた点だけを残す（同じ道のりの間に経った時間は、次に動いた点の時刻に含まれる）
        var keep = [0]
        for i in 1..<max(cum.count, 1) where cum[i] - cum[keep.last!] > 1e-6 { keep.append(i) }

        var gx: [Float], gy: [Float], stay: [Double], at: [Double]       // at：その点を通った時刻
        if total > 0, keep.count >= 2 {
            let n = max(3, Int(total / spacing) + 1)
            let xs = keep.map { cum[$0] }
            var from = 0
            at = []
            gx = []; gy = []
            for k in 0..<n {
                let g = k == n - 1 ? total : total * Double(k) / Double(n - 1)
                while from < xs.count - 2, g >= xs[from + 1] { from += 1 }
                let w = min(max((g - xs[from]) / (xs[from + 1] - xs[from]), 0), 1)
                let i = keep[from], j = keep[from + 1]
                gx.append(Float(points[i][0] + (points[j][0] - points[i][0]) * w))
                gy.append(Float(points[i][1] + (points[j][1] - points[i][1]) * w))
                at.append(t[i] + (t[j] - t[i]) * w)
            }
            stay = zip(at, at.dropFirst()).map { $1 - $0 }
            stay.append(max(t.last! - at.last!, 0))          // 最後は、終点での滞在
        } else {                                                // ほとんど動かない（1 キーだけ）
            let n = Double(points.count)
            gx = Array(repeating: Float(points.reduce(0) { $0 + $1[0] } / n), count: 3)
            gy = Array(repeating: Float(points.reduce(0) { $0 + $1[1] } / n), count: 3)
            stay = Array(repeating: max(t.last!, 1e-3) / 3, count: 3)
            at = (1...3).map { t.last! * Double($0) / 3 }
        }

        let median = Self.median(stay.filter { $0 > 0 }) ?? 1
        var out: [Float] = [], times: [Double] = []
        out.reserveCapacity((gx.count + 16) * size)
        for k in gx.indices {
            let ratio = stay[k] / max(median, 1e-4)
            var row: [Float] = [(gx[k] - 4.75) / 5, (gy[k] - 1) / 1.5,
                                k > 0 ? (gx[k] - gx[k - 1]) / Float(spacing) : 0, k > 0 ? (gy[k] - gy[k - 1]) / Float(spacing) : 0]
            for c in symbols.indices {
                let dx = gx[k] - keys[2 * c], dy = gy[k] - keys[2 * c + 1]
                row.append(exp(-(dx * dx + dy * dy) / Float(2 * 0.4 * 0.4)))
            }
            row.append(Float(min(max(log(max(ratio, 1e-3)), -2), 4)))
            out += row
            times.append(at[k])
            // 長く止まった点は、向きを 0 にした同じ点を足す（重なる文字を読めるだけのフレームを確保する）
            let extra = Int(min(max(ratio.rounded(.down) - 2, 0), maxExtra))
            if extra > 0 {
                row[2] = 0
                row[3] = 0
                for n in 1...extra {
                    out += row
                    times.append(at[k] + stay[k] * Double(n) / Double(extra + 1))
                }
            }
        }
        return (out, times)
    }

    private static func median(_ v: [Double]) -> Double? {
        guard !v.isEmpty else { return nil }
        let s = v.sorted(), m = s.count / 2
        return s.count % 2 == 1 ? s[m] : (s[m - 1] + s[m]) / 2
    }
}
