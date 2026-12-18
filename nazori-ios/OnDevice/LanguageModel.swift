import Foundation
import llama

/// llama.cpp で動かす言語モデル（zenz に、学習した差分を足し込んで縮めたもの）。計算は CPU か GPU。
/// 「枝」は、共通の出だしを分け合う続きの記憶。枝 0 には、なぞった線の列だけを入れておき、ほかの枝はそこから分ける。
final class LanguageModel {
    enum Failure: Error { case cannotLoad, outOfMemory }

    /// 計算する場所。
    enum Processor: Equatable {
        case cpu(threads: Int32)
        /// batch：線の列を一度に入れる数。大きいほど速いが、作業場所も大きい。
        /// compact：続きの記憶を 8 ビットにして、大きさを約半分にする。**キーボードでは使わない**：記憶を詰め直すとき（llama_kv_cache_defrag）に
        /// llama.cpp b4846 が値を壊すか、落ちる（onphone/結果.md、2026-12-18）。速さを測るときだけに使う。
        case gpu(batch: UInt32, compact: Bool)
    }

    static let trunk: Int32 = 0

    let vocabulary: Int
    private let model: OpaquePointer
    private let context: OpaquePointer
    private let branches: Int32
    private var inUse: Set<Int32> = []
    private var trunkContents: [Float] = []         // 枝 0 に入っている列

    /// memory：記憶の数（1 つ 約 37 KB）。
    init(contentsOf url: URL, memory: Int, branches: Int32, processor: Processor) throws {
        llama_log_set({ _, _, _ in }, nil)
        llama_backend_init()
        var m = llama_model_default_params()
        let cpuOnly = UnsafeMutablePointer<ggml_backend_dev_t?>.allocate(capacity: 1)      // 空の一覧：GPU を使わない
        cpuOnly.initialize(to: nil)
        defer { cpuOnly.deallocate() }
        switch processor {
        case .cpu:
            m.n_gpu_layers = 0
            m.devices = cpuOnly
        case .gpu: m.n_gpu_layers = 99
        }
        guard let model = llama_model_load_from_file(url.path, m) else { throw Failure.cannotLoad }
        var c = llama_context_default_params()
        c.n_ctx = UInt32(memory)
        c.n_batch = 512
        c.n_seq_max = UInt32(branches)
        switch processor {
        case .cpu(let threads):
            c.n_ubatch = 16                          // 32 以上だと、重みを元の大きさに戻して計算する道に入り、メモリを約 19 MB 余分に使う
            c.n_threads = threads
            c.n_threads_batch = threads
        case .gpu(let batch, let compact):
            c.n_ubatch = batch
            c.n_threads = 2
            c.n_threads_batch = 2
            c.flash_attn = true
            if compact {
                c.type_k = GGML_TYPE_Q8_0
                c.type_v = GGML_TYPE_Q8_0
            }
        }
        guard let context = llama_init_from_model(model, c) else {
            llama_model_free(model)
            throw Failure.cannotLoad
        }
        self.model = model
        self.context = context
        self.branches = branches
        vocabulary = Int(llama_vocab_n_tokens(llama_model_get_vocab(model)))
    }

    deinit {
        llama_free(context)
        llama_model_free(model)
    }

    /// 列（個数 × 768）を枝 0 に入れる。返すのは、次の文字の対数確率。前に入れた列と同じ出だしは、計算し直さずに使う。
    func start(with embeddings: [Float]) throws -> [Float] {
        remove(Array(inUse))
        let width = GestureEncoder.modelWidth, count = embeddings.count / width, chunk = 512
        var from = 0
        while from < count - 1, (from + 1) * width <= trunkContents.count,          // 最後の 1 つは、答えを出すために必ず計算する
              embeddings[from * width..<(from + 1) * width] == trunkContents[from * width..<(from + 1) * width] { from += 1 }
        llama_kv_cache_seq_rm(context, Self.trunk, Int32(from), -1)
        trunkContents = []                           // 途中で失敗したら、次は最初から
        var last = 0
        while from < count {
            let n = min(chunk, count - from)
            try embeddings.withUnsafeBufferPointer { p in
                try decode(embeddings: UnsafeMutablePointer(mutating: p.baseAddress! + from * width), positions: (from..<from + n).map(Int32.init),
                           branches: Array(repeating: Self.trunk, count: n), wantsLast: from + n == count)
            }
            from += n
            last = n - 1
        }
        trunkContents = embeddings
        return logProbs(at: last)
    }

    /// 文字の列を枝 0 に入れる（線を使わない、ふつうの変換のとき）。返すのは、次の文字の対数確率。
    func start(with tokens: [Int32]) throws -> [Float] {
        remove(Array(inUse))
        llama_kv_cache_seq_rm(context, Self.trunk, -1, -1)
        trunkContents = []
        try decode(tokens: tokens, positions: tokens.indices.map(Int32.init), branches: tokens.map { _ in Self.trunk }, wantsLast: true)
        return logProbs(at: tokens.count - 1)
    }

    /// 枝ごとに 1 文字のばす。返すのは、枝ごとの、次の文字の対数確率。
    func extend(_ tokens: [Int32], branches: [Int32], position: Int32) throws -> [[Float]] {
        try extend(tokens, branches: branches, positions: Array(repeating: position, count: tokens.count))
    }

    func extend(_ tokens: [Int32], branches: [Int32], positions: [Int32]) throws -> [[Float]] {
        try decode(tokens: tokens, positions: positions, branches: branches, wantsLast: false)
        return tokens.indices.map(logProbs)
    }

    /// 枝を分ける。返すのは、新しい枝。
    func copy(_ parents: [Int32]) -> [Int32] {
        let free = (1..<branches).filter { !inUse.contains($0) }.prefix(parents.count)
        precondition(free.count == parents.count, "枝が足りない")
        for (branch, parent) in zip(free, parents) { llama_kv_cache_seq_cp(context, parent, branch, -1, -1) }
        inUse.formUnion(free)
        return Array(free)
    }

    /// いま使っている記憶の数。
    var usedMemory: Int { Int(llama_get_kv_cache_used_cells(context)) }

    func remove(_ old: [Int32]) {
        for b in old where b != Self.trunk && inUse.remove(b) != nil { llama_kv_cache_seq_rm(context, b, -1, -1) }
    }

    private func logProbs(at index: Int) -> [Float] {
        var p = Array(UnsafeBufferPointer(start: llama_get_logits_ith(context, Int32(index)), count: vocabulary))
        p.withUnsafeMutableBufferPointer { logSoftmax($0) }
        return p
    }

    /// wantsLast：答えが要るのは最後の 1 つだけ。false なら全部。
    private func decode(tokens: [Int32]? = nil, embeddings: UnsafeMutablePointer<Float>? = nil, positions: [Int32], branches: [Int32], wantsLast: Bool) throws {
        let n = positions.count
        var tokens = tokens ?? [], positions = positions, branches = branches
        var counts = [Int32](repeating: 1, count: n)
        var wanted = (0..<n).map { Int8(!wantsLast && embeddings == nil || wantsLast && $0 == n - 1 ? 1 : 0) }
        let status = branches.withUnsafeMutableBufferPointer { b in
            tokens.withUnsafeMutableBufferPointer { t in
                var lists: [UnsafeMutablePointer<Int32>?] = (0..<n).map { b.baseAddress! + $0 }
                let token = embeddings == nil ? t.baseAddress : nil
                func run() -> Int32 {
                    llama_decode(context, llama_batch(n_tokens: Int32(n), token: token, embd: embeddings, pos: &positions, n_seq_id: &counts, seq_id: &lists, logits: &wanted))
                }
                let first = run()
                guard first == 1 else { return first }
                llama_kv_cache_defrag(context)       // すき間が散らばって入らない：詰めてから、もう一度
                llama_kv_cache_update(context)
                return run()
            }
        }
        guard status == 0 else { throw Failure.outOfMemory }
    }
}
