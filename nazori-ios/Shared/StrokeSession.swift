import CoreGraphics
import Foundation

/// 1 本の線（指を置いてから離すまで）の記録。項目の名前と単位は、Web の収集画面（nazori-one-stroke-v2）の attempts に合わせる。
struct StrokeRecord: Codable, Equatable {
    enum Status: String, Codable {
        case piece          // まだ決めていない
        case accepted       // 確定した
        case undone         // 「最後の 1 本を消す」で消した
    }

    /// その入力の何本目か（1 から）。
    let piece: Int
    /// [x, y, t]。x・y はキーの中心が整数になる単位、t は指を置いてからの秒。
    var points: [[Double]] = []
    /// 入力の最初の線を置いた時刻からの秒。
    let start_s: Double
    var end_s: Double?
    var decision_s: Double?
    /// "up"（指を離した）か "cancel"（電話などで中断された）。
    var end_type: String?
    var tap = false
    var status = Status.piece

    /// 指が、キー半分より動いたか。動いていなければ、文字のキーを 1 つ押しただけ（となりのキーまでは 1）。
    var hasMoved: Bool { points.contains { hypot($0[0] - points[0][0], $0[1] - points[0][1]) >= Self.smallestMove } }
    static let smallestMove = 0.5
}

/// 確定した 1 回の入力。あとの段で、モデル（またはサーバー）に渡すのはこの形。
struct ConfirmedInput: Codable {
    struct Canvas: Codable {
        let layout: String
        let cols: Int
        let aspect, cssW, cssH, keyW, keyH, ox, oy: Double
        let mode: KeyboardMode
        let unit: Double
    }

    var schema = "nazori-ios-input-v1"
    let layout: String
    let canvas: Canvas
    /// 確定した線と、途中で消した線。なぞった順。
    let attempts: [StrokeRecord]

    var accepted: [StrokeRecord] { attempts.filter { $0.status == .accepted } }
}

/// 確定するまでの線をためておく。指を離しても文は終わらず、何本でも続けられる。
struct StrokeSession {
    private(set) var pieces: [StrokeRecord] = []
    private(set) var active: StrokeRecord?
    private var undone: [StrokeRecord] = []
    private var origin: TimeInterval?
    private var activeStart: TimeInterval = 0

    var hasPieces: Bool { !pieces.isEmpty }
    /// 描く線（たまった線と、今なぞっている線）。
    var visible: [StrokeRecord] { pieces + (active.map { [$0] } ?? []) }

    mutating func begin(at time: TimeInterval) {
        let origin = self.origin ?? time
        self.origin = origin
        activeStart = time
        active = StrokeRecord(piece: pieces.count + 1, start_s: Self.seconds(time - origin))
    }

    /// 点を足す。時刻が進んでいない点は捨てる（Web と同じ）。
    mutating func append(x: Double, y: Double, at time: TimeInterval) {
        guard x.isFinite, y.isFinite, active != nil else { return }
        let t = Self.seconds(time - activeStart)
        if let last = active?.points.last, t <= last[2] { return }
        active?.points.append([Self.round(x, 1e4), Self.round(y, 1e4), t])
    }

    mutating func end(type: String, at time: TimeInterval) {
        guard var row = active else { return }
        active = nil
        guard !row.points.isEmpty else { return }
        row.end_type = type
        row.end_s = max(Self.seconds(time - (origin ?? time)), Self.round(row.start_s + (row.points.last?[2] ?? 0), 1e6))
        row.tap = !row.hasMoved
        pieces.append(row)
    }

    /// 最後に離した線が、キーを 1 つ押しただけなら、線から外す。外したら true。
    mutating func dropTap() -> Bool {
        guard active == nil, pieces.last?.tap == true else { return false }
        pieces.removeLast()
        return true
    }

    /// 離した線を忘れる（文として決めたあと）。今なぞっている線は残す。
    mutating func dropPieces() { pieces = [] }

    /// 最後の 1 本を消す。
    mutating func undoLast(at time: TimeInterval) {
        guard active == nil, var row = pieces.popLast() else { return }
        row.status = .undone
        row.decision_s = Self.seconds(time - (origin ?? time))
        undone.append(row)
    }

    /// 確定する。たまった線を返して、空に戻る。
    mutating func confirm(geometry: KeyboardGeometry, at time: TimeInterval) -> ConfirmedInput? {
        guard active == nil, hasPieces else { return nil }
        let now = Self.seconds(time - (origin ?? time))
        let accepted = pieces.map { row in
            var row = row
            row.status = .accepted
            row.decision_s = now
            return row
        }
        let attempts = (accepted + undone).sorted { $0.start_s < $1.start_s }
        self = StrokeSession()
        let g = geometry
        return ConfirmedInput(
            layout: KeyboardGeometry.layoutName,
            canvas: .init(layout: KeyboardGeometry.layoutName, cols: KeyboardGeometry.columns,
                          aspect: KeyboardGeometry.rowPitch / g.keyPitch, cssW: g.width, cssH: KeyboardGeometry.height,
                          keyW: g.keyPitch, keyH: KeyboardGeometry.rowPitch, ox: g.originX, oy: 0, mode: g.mode, unit: g.unit),
            attempts: attempts)
    }

    private static func seconds(_ t: TimeInterval) -> Double { round(max(0, t), 1e6) }
    private static func round(_ v: Double, _ scale: Double) -> Double { (v * scale).rounded() / scale }
}
