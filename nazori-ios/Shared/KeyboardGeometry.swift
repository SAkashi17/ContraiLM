import CoreGraphics
import Foundation

/// キーボードの形。記録にもこの名前で残す（Web の収集画面の kbMode と同じ）。
enum KeyboardMode: String, Codable, CaseIterable {
    case full, right, left
}

/// 文字のキー以外のキー。
enum FunctionKey: CaseIterable {
    case shift, delete, numbers, emoji, globe, space, enter, chevron
}

/// 文字のキーに並べるもの。並びは iOS 27 の標準のローマ字キーボードに合わせる。
enum KeyPage {
    case letters, capitals, numbers, symbols

    /// 上から 3 段。
    var rows: [[String]] {
        switch self {
        case .letters: KeyboardGeometry.rows.map { $0.map(String.init) }
        case .capitals: KeyboardGeometry.rows.map { $0.map { String($0).uppercased() } }
        case .numbers: [["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"], ["-", "/", ":", "@", "(", ")", "「", "」", "¥", "&"], Self.punctuation]
        case .symbols: [["[", "]", "{", "}", "#", "%", "^", "*", "+", "="], ["_", "\\", ";", "|", "<", ">", "\"", "'", "$", "€"], Self.punctuation]
        }
    }

    private static let punctuation = ["。", "、", "？", "！", "・"]
}

/// iPhone の日本語ローマ字キーボードの配置（iphone-ja-v1）と、座標の換算。
///
/// 寸法は、本人の iPhone の画面写真（横 1320 px）から測った値。`nazori/webapp/build_onestroke_pilot.py` の
/// MULTI_CONSTS・MULTI_KEYS・MULTI_GEOMETRY と同じ（横は画面の幅に比例させ、縦は pt で固定する）。
/// 記録する座標は「キーの中心が整数になる単位」：q の中心が (0, 0)、1 キー右が x＋1、1 段下が y＋1。
struct KeyboardGeometry {
    static let layoutName = "iphone-ja-v1"
    static let rows: [[Character]] = ["qwertyuiop", "asdfghjkl-", "zxcvbnm"].map(Array.init)
    static let offsets: [Double] = [0, 0, 1.5]
    static let columns = 10
    static let photoWidth = 1320.0
    static let rowPitch = 56.0                 // 段の間隔（写真の 168 ÷ 3）
    static let keyHeight = 134.0 / 3
    static let topMargin = 17.0 / 3
    static let height = rowPitch * 4

    let mode: KeyboardMode
    let width: Double
    /// 地球儀のキー（次のキーボードへ）を出すか。ホームボタンのある iPhone では、キーボードの側で出す必要がある。
    let showsGlobe: Bool

    init(mode: KeyboardMode, width: Double, showsGlobe: Bool = false) {
        self.mode = mode
        self.width = width
        self.showsGlobe = showsGlobe
    }

    // MARK: 写真の座標（横 1320 の単位）

    private struct Spec {
        let originX, pitch, keyWidth: Double
        let shift, delete, numbers, space, enter: ClosedRange<Double>
        let chevron: (centerX: Double, label: String)?
    }

    private static let specs: [KeyboardMode: Spec] = [
        .full: Spec(originX: 10, pitch: 130, keyWidth: 110, shift: 20...170, delete: 1150...1300,
                    numbers: 20...325, space: 344...975, enter: 994...1300, chevron: nil),
        .right: Spec(originX: 357, pitch: 96, keyWidth: 78, shift: 366...473, delete: 1201...1308,
                     numbers: 366...588, space: 606...1068, enter: 1086...1308, chevron: (100, "‹")),
        .left: Spec(originX: 3, pitch: 96, keyWidth: 78, shift: 12...119, delete: 847...954,
                    numbers: 12...234, space: 252...714, enter: 732...954, chevron: (1220, "›")),
    ]

    private var spec: Spec { Self.specs[mode]! }

    /// 写真の 1 px が、この画面で何 pt か。
    var unit: Double { width / Self.photoWidth }
    /// キーの間隔（pt）。
    var keyPitch: Double { spec.pitch * unit }
    /// キーの枠（間隔ぶんの幅）の左端（pt）。
    var originX: Double { spec.originX * unit }
    var chevronLabel: String? { spec.chevron?.label }

    // MARK: 座標の換算

    /// 画面の位置（キーの並びの左上が原点、pt）→ キーの中心が整数になる単位。
    func keyUnits(_ p: CGPoint) -> (x: Double, y: Double) {
        ((Double(p.x) - originX) / keyPitch - 0.5, Double(p.y) / Self.rowPitch - 0.5)
    }

    /// キーの中心が整数になる単位 → 画面の位置。
    func point(x: Double, y: Double) -> CGPoint {
        CGPoint(x: (x + 0.5) * keyPitch + originX, y: (y + 0.5) * Self.rowPitch)
    }

    // MARK: キーの枠

    struct LetterKey {
        let letter: Character
        let x, y: Double              // キーの中心（キーの単位）
    }

    static let letterKeys: [LetterKey] = rows.enumerated().flatMap { r, letters in
        letters.enumerated().map { c, letter in LetterKey(letter: letter, x: Double(c) + offsets[r], y: Double(r)) }
    }

    func frame(of key: LetterKey) -> CGRect {
        let center = spec.originX + (key.x + 0.5) * spec.pitch
        return box((center - spec.keyWidth / 2)...(center + spec.keyWidth / 2), row: Int(key.y))
    }

    /// その画面の、文字のキーと枠。3 段目が 5 個の画面では、7 個分の幅を 5 つに分ける。
    func characterKeys(_ page: KeyPage) -> [(label: String, frame: CGRect)] {
        page.rows.enumerated().flatMap { r, row in
            let pitch = row.count == 5 ? spec.pitch * 7 / 5 : spec.pitch
            let left = spec.originX + Self.offsets[r] * spec.pitch + (spec.pitch - spec.keyWidth) / 2
            return row.enumerated().map { c, label in
                let x = left + Double(c) * pitch
                return (label, box(x...(x + pitch - (spec.pitch - spec.keyWidth)), row: r))
            }
        }
    }

    func frame(of key: FunctionKey) -> CGRect? {
        switch key {
        case .shift: return box(spec.shift, row: 2)
        case .delete: return box(spec.delete, row: 2)
        case .numbers: return box(spec.numbers.lowerBound...(middleOfNumbers - 9), row: 3)
        case .emoji: return showsGlobe ? nil : besideNumbers
        case .globe: return showsGlobe ? besideNumbers : nil
        case .space: return box(spec.space, row: 3)
        case .enter: return box(spec.enter, row: 3)
        case .chevron:
            guard let chevron = spec.chevron else { return nil }
            return CGRect(x: (chevron.centerX - 90) * unit, y: Self.rowPitch, width: 180 * unit, height: Self.rowPitch * 2)
        }
    }

    /// その位置から触り始めたときに押したことになる、文字以外のキー。すき間は、半分ずつ近いキーに入れる。
    /// nil なら、なぞりの始まりとして扱う。
    func functionKey(at p: CGPoint) -> FunctionKey? {
        FunctionKey.allCases.first { key in
            frame(of: key).map { $0.insetBy(dx: -10 * unit, dy: -(Self.rowPitch - Self.keyHeight) / 2).contains(p) } ?? false
        }
    }

    private var besideNumbers: CGRect { box((middleOfNumbers + 9)...spec.numbers.upperBound, row: 3) }
    private var middleOfNumbers: Double { (spec.numbers.lowerBound + spec.numbers.upperBound) / 2 }

    private func box(_ x: ClosedRange<Double>, row: Int) -> CGRect {
        CGRect(x: x.lowerBound * unit, y: Self.topMargin + Double(row) * Self.rowPitch,
               width: (x.upperBound - x.lowerBound) * unit, height: Self.keyHeight)
    }
}
