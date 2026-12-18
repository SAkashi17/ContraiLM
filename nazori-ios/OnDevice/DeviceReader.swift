import Foundation
import os

/// 読み取りを、別のスレッドで 1 つずつ動かす。新しい線が来たら、前の計算は途中でやめる。
final class DeviceReader {
    /// キーボードを開き直すたびに画面は作り直されるが、モデルは 1 度だけ読み込んで使い回す。
    static let shared = DeviceReader()

    private static let maxFrames = 1024                      // 学習で見た長さまで

    private let queue = DispatchQueue(label: "dev.nazori.reader", qos: .userInitiated)
    private let newest = OSAllocatedUnfairLock(initialState: 0)
    private var reader: SentenceReader?                      // queue の中だけで触る
    /// 直前に切った線（続きをなぞっている間は、同じものを何度も使う）。queue の中だけで触る。
    private var trimmed: (base: Base, result: (strokes: [[[Double]]], kept: SentenceReader.Kept)?)?
    /// 直前の 1 文にかかった時間（秒）。
    private(set) var lastDuration: TimeInterval = 0

    /// 続きの前にある、もう変えない文（後ろの文字を消して残した文や、打った文字）。
    struct Base: Equatable {
        /// 消す前の線（学習の配置）と、その読み・文。打った文字だけなら、線は空。
        let strokes: [[[Double]]]
        let reading: Reading
        /// 残した文（reading.text の出だし）。
        var kept: String
    }

    struct Answer {
        /// 文の候補（点数の高い順、同じ文は 1 つ）。最後に、1 位の読みをひらがなとカタカナで足す。
        let readings: [Reading]
        /// 読んだ線（学習の配置）。
        let strokes: [[[Double]]]
    }

    /// モデルを読み込んでおく（最初の 1 文を待たせないため）。
    func prepare() {
        queue.async { _ = try? self.loaded() }
    }

    /// メモリが足りなくなりそうなとき：モデルを手放す。次に読むときに、また読み込む。
    func release() {
        queue.async { self.reader = nil }
    }

    /// seq は、新しいほど大きい番号。isDraft は、まだなぞっている途中の線（候補を減らして速く読む）。
    func read(_ strokes: [StrokeRecord], after base: Base?, seq: Int, isDraft: Bool) async -> Result<Answer, ReaderError> {
        newest.withLock { $0 = seq }
        return await withCheckedContinuation { done in
            queue.async {
                let isOutdated = { self.newest.withLock { $0 != seq } }
                guard !isOutdated() else { return done.resume(returning: .failure(.outdated)) }
                let start = Date()
                let result = self.read(strokes, after: base, settings: isDraft ? .draft : .standard, isCancelled: isOutdated)
                self.lastDuration = Date().timeIntervalSince(start)
                done.resume(returning: result)
            }
        }
    }

    /// 打ったかなを変換する。候補は、点数の高い順。seq は read と共通。
    func convert(_ kana: String, seq: Int) async -> Result<[String], ReaderError> {
        newest.withLock { $0 = seq }
        return await withCheckedContinuation { done in
            queue.async {
                let isOutdated = { self.newest.withLock { $0 != seq } }
                guard !isOutdated() else { return done.resume(returning: .failure(.outdated)) }
                guard let reader = try? self.loaded() else { return done.resume(returning: .failure(.cannotLoad)) }
                let start = Date()
                let found = try? reader.convert(kana, isCancelled: isOutdated)
                self.lastDuration = Date().timeIntervalSince(start)
                done.resume(returning: found.map(Result.success) ?? .failure(isOutdated() ? .outdated : .tooLong))
            }
        }
    }

    private func read(_ new: [StrokeRecord], after base: Base?, settings: SentenceReader.Settings, isCancelled: () -> Bool) -> Result<Answer, ReaderError> {
        guard let reader = try? loaded() else { return .failure(.cannotLoad) }
        let new = new.map { Features.toTrainingLayout($0.points) }
        var strokes = new, kept: SentenceReader.Kept?, before = ""
        if let base {
            let isReadable = !base.strokes.isEmpty && !base.reading.kana.isEmpty       // 打った文字が混ざると、線と読みを対応させられない
            if isReadable, trimmed?.base != base { trimmed = (base, reader.trim(base.strokes, reading: base.reading.kana, surface: base.reading.text, keeping: base.kept)) }
            if isReadable, let t = trimmed?.result {
                strokes = t.strokes + new
                kept = t.kept
            } else {
                before = base.kept                           // 線を切る所が決められない：残した文の後ろに、続きだけを読んで足す
            }
        }
        let features = strokes.map(reader.features)
        guard features.reduce(0, { $0 + $1.count }) <= Self.maxFrames * Features.size else { return .failure(.tooLong) }
        do {
            let found = try reader.read(features: features, keeping: kept, settings: settings, isCancelled: isCancelled).map {
                Reading(kana: before.isEmpty ? $0.reading : "", text: before + $0.surface)
            }
            let kana = kept == nil && before.isEmpty ? found.first.map { r in [r.kana.applyingTransform(.hiraganaToKatakana, reverse: true) ?? "", r.kana].map { Reading(kana: r.kana, text: $0) } } ?? [] : []
            var seen = Set<String>()
            return .success(Answer(readings: (found + kana).filter { $0.text != before && !$0.text.isEmpty && seen.insert($0.text).inserted }, strokes: strokes))
        } catch SentenceReader.Failure.cancelled {
            return .failure(.outdated)
        } catch {
            return .failure(.tooLong)
        }
    }

    /// GPU は CPU の約 2.5 倍速いが、メモリを約 65 MB 使う（CPU は約 31 MB）。上限までの空きが足りるときだけ使う（onphone/結果.md）。
    private static let roomForGPU = 80.0
    private(set) var usesGPU = false

    private func loaded() throws -> SentenceReader {
        if let reader { return reader }
        func file(_ name: String, _ type: String) throws -> URL {
            guard let url = Bundle(for: Self.self).url(forResource: name, withExtension: type) else { throw CocoaError(.fileNoSuchFile) }
            return url
        }
        usesGPU = Double(os_proc_available_memory()) / 1_048_576 > Self.roomForGPU       // シミュレータでは 0 なので、CPU になる
        let processor: LanguageModel.Processor = usesGPU ? .gpu(batch: 64, compact: false) : .cpu(threads: Int32(ProcessInfo.processInfo.activeProcessorCount))
        let reader = try SentenceReader(weights: file("reader", "bin"), vocabulary: file("vocab", "bin"), model: file("model", "gguf"), lexicon: file("lexicon", "bin"),
                                        processor: processor)
        self.reader = reader
        return reader
    }
}
