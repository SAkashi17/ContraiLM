import Accelerate

/// 読み取り部（畳み込み＋Transformer 6 層＋CTC）と、LLM へのつなぎ部。`nazori/llm/encoder.py` と `swipe_llm.py` を書き直したもの。
struct GestureEncoder {
    /// 1 本の線を読んだ結果。
    struct Output {
        /// 文字（0 は空白、1〜27 はローマ字）の対数確率。（フレーム数 × 28）
        let logProbs: [Float]
        /// LLM に入れる列。（個数 × 768）
        let embeddings: [Float]
    }

    static let classes = 28
    static let modelWidth = 768
    private static let d = 192, heads = 4, layers = 6, stack = 2

    let weights: Weights

    /// feats：線ごとの特徴量。学習と同じく、いちばん長い線に合わせて 32 の倍数まで 0 で埋めた形で計算する。
    func callAsFunction(_ feats: [[Float]]) -> [Output] {
        let longest = feats.map { $0.count / Features.size }.max() ?? 0
        let padded = (longest + 31) / 32 * 32
        return feats.map { encode($0, padded: padded) }
    }

    private func encode(_ feats: [Float], padded: Int) -> Output {
        let d = Self.d, frames = feats.count / Features.size
        let valid = (frames - 1) / 2 + 1                          // 読み取りに使うフレーム数
        let n = min((valid + Self.stack - 1) / Self.stack * Self.stack, padded / 2)      // つなぎ部は 2 フレームずつ使うので、埋めた所を 1 つ含むことがある

        // 入口の線形層と ReLU。埋めたフレームも計算する（畳み込みの端が、学習と同じになるように）
        let inputFrames = min(padded, 2 * n + 2)
        var x = [Float](repeating: 0, count: inputFrames * Features.size)
        x.replaceSubrange(0..<min(feats.count, x.count), with: feats.prefix(x.count))
        var h = linear(x, rows: inputFrames, "enc.inp")
        vDSP.threshold(h, to: 0, with: .clampToThreshold, result: &h)

        // 畳み込み（幅 5、2 つおき）：窓を並べて、1 回の行列の掛け算にする
        let width = 5
        var windows = [Float](repeating: 0, count: n * d * width)
        for t in 0..<n {
            for k in 0..<width {
                let from = 2 * t + k - 2
                guard (0..<inputFrames).contains(from) else { continue }
                for c in 0..<d { windows[(t * d + c) * width + k] = h[from * d + c] }
            }
        }
        h = linear(windows, rows: n, "enc.conv")
        for t in 0..<n {
            for c in stride(from: 0, to: d, by: 2) {
                let a = Float(t) * exp(Float(c) * (-log(10000) / Float(d)))
                h[t * d + c] += sin(a)
                h[t * d + c + 1] += cos(a)
            }
        }
        for layer in 0..<Self.layers {
            let name = "enc.enc.layers.\(layer)."
            h = vDSP.add(h, attention(normalized(h, rows: n, name + "norm1"), rows: n, valid: valid, name + "self_attn."))
            var f = linear(normalized(h, rows: n, name + "norm2"), rows: n, name + "linear1")
            vDSP.threshold(f, to: 0, with: .clampToThreshold, result: &f)
            h = vDSP.add(h, linear(f, rows: n, name + "linear2"))
        }
        h = normalized(h, rows: n, "enc.norm")

        var logits = linear(Array(h.prefix(valid * d)), rows: valid, "enc.out")
        logits.withUnsafeMutableBufferPointer { p in
            for t in 0..<valid { logSoftmax(UnsafeMutableBufferPointer(rebasing: p[t * Self.classes..<(t + 1) * Self.classes])) }
        }

        let count = (valid + Self.stack - 1) / Self.stack
        h += [Float](repeating: 0, count: max(0, count * Self.stack * d - h.count))
        var e = linear(Array(h.prefix(count * Self.stack * d)), rows: count, "proj.0")
        for i in e.indices { e[i] = 0.5 * e[i] * (1 + erff(e[i] * Float(0.5).squareRoot())) }       // GELU
        return Output(logProbs: logits, embeddings: linear(e, rows: count, "proj.2"))
    }

    private func attention(_ x: [Float], rows n: Int, valid: Int, _ name: String) -> [Float] {
        let d = Self.d, head = d / Self.heads
        let qkv = multiply(x, rows: n, weights[name + "in_proj_weight"], bias: weights[name + "in_proj_bias"])       // (n × 3d)
        var out = [Float](repeating: 0, count: n * d)
        var scores = [Float](repeating: 0, count: n * valid)
        for i in 0..<Self.heads {
            qkv.withUnsafeBufferPointer { p in
                let q = p.baseAddress! + i * head, k = q + d, v = k + d
                gemm(n, valid, head, scale: 1 / Float(head).squareRoot(), q, 3 * d, k, 3 * d, transposed: true, &scores, valid)
                scores.withUnsafeMutableBufferPointer { s in
                    for t in 0..<n {
                        var row = UnsafeMutableBufferPointer(rebasing: s[t * valid..<(t + 1) * valid])
                        logSoftmax(row)
                        vForce.exp(row, result: &row)
                    }
                }
                out.withUnsafeMutableBufferPointer { o in
                    gemm(n, head, valid, scores, valid, v, 3 * d, transposed: false, o.baseAddress! + i * head, d)
                }
            }
        }
        return linear(out, rows: n, name + "out_proj")
    }

    private func normalized(_ x: [Float], rows n: Int, _ name: String) -> [Float] {
        let d = Self.d, g = weights[name + ".weight"].values, b = weights[name + ".bias"].values
        var out = x
        for t in 0..<n {
            let r = t * d..<(t + 1) * d
            let mean = vDSP.mean(x[r])
            let variance = vDSP.meanSquare(vDSP.add(-mean, x[r]))
            let s = 1 / (variance + 1e-5).squareRoot()
            for c in 0..<d { out[t * d + c] = (x[t * d + c] - mean) * s * g[c] + b[c] }
        }
        return out
    }

    private func linear(_ x: [Float], rows n: Int, _ name: String) -> [Float] {
        multiply(x, rows: n, weights[name + ".weight"], bias: weights[name + ".bias"])
    }

    /// x（n × 入力）と、重み（出力 × 入力）の転置を掛けて、bias を足す。
    private func multiply(_ x: [Float], rows n: Int, _ w: Weights.Tensor, bias: Weights.Tensor) -> [Float] {
        let outputs = w.shape[0], inputs = w.count / outputs
        precondition(x.count == n * inputs)
        var y = [Float](repeating: 0, count: n * outputs)
        for t in 0..<n { for c in 0..<outputs { y[t * outputs + c] = bias.values[c] } }
        gemm(n, outputs, inputs, x, inputs, w.values, inputs, transposed: true, adding: true, &y, outputs)
        return y
    }
}

/// 行列の掛け算：c（m × n）＝ scale × a（m × k）× b。transposed なら、b は（n × k）を転置して使う。adding なら、c に足す。
private func gemm(_ m: Int, _ n: Int, _ k: Int, scale: Float = 1, _ a: UnsafePointer<Float>, _ lda: Int, _ b: UnsafePointer<Float>, _ ldb: Int,
                  transposed: Bool, adding: Bool = false, _ c: UnsafeMutablePointer<Float>, _ ldc: Int) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, transposed ? CblasTrans : CblasNoTrans, Int32(m), Int32(n), Int32(k), scale, a, Int32(lda), b, Int32(ldb),
                adding ? 1 : 0, c, Int32(ldc))
}

/// その場で対数確率にする。
func logSoftmax(_ p: UnsafeMutableBufferPointer<Float>) {
    var p = p
    let top = vDSP.maximum(p)
    var sum: Float = 0
    for v in p { sum += exp(v - top) }
    vDSP.add(-(top + log(sum)), p, result: &p)
}
