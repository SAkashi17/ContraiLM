import UIKit

protocol KeyCanvasViewDelegate: AnyObject {
    func canvasStrokeBegan(at time: TimeInterval)
    func canvasStrokeMoved(to points: [(x: Double, y: Double, time: TimeInterval)])
    func canvasStrokeEnded(type: String, at time: TimeInterval)
    func canvasPressed(_ key: FunctionKey)
    func canvasReleased(_ key: FunctionKey)
}

/// キーの並びと、なぞった線を描き、指の動きを受け取る画面。
///
/// 文字のキー（とその周り）から触り始めたら、なぞりの始まり。シフト・削除・下の段のキーから触り始めたら、ボタンとして扱う。
/// なぞっている間は、どのキーの上を通っても線のまま。2 本目の指は無視する。
final class KeyCanvasView: UIView {
    weak var delegate: KeyCanvasViewDelegate?

    var mode: KeyboardMode = .full { didSet { if mode != oldValue { setNeedsDisplay() } } }
    var showsGlobe = false { didSet { if showsGlobe != oldValue { setNeedsDisplay() } } }
    /// 確定を待っている線があるか（改行のキーが「確定」に変わる）。
    var hasPending = false { didSet { if hasPending != oldValue { setNeedsDisplay() } } }

    var geometry: KeyboardGeometry { KeyboardGeometry(mode: mode, width: bounds.width, showsGlobe: showsGlobe) }

    private enum Tracking {
        case stroke(UITouch)
        case key(UITouch, FunctionKey)
    }

    private var tracking: Tracking?
    private let olderLines = CAShapeLayer()
    private let newestLine = CAShapeLayer()
    private let olderDots = CAShapeLayer()
    private let newestDot = CAShapeLayer()
    private let endDot = CAShapeLayer()

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = Palette.background
        isMultipleTouchEnabled = false
        contentMode = .redraw
        clipsToBounds = true
        for line in [olderLines, newestLine] {
            line.fillColor = nil
            line.lineCap = .round
            line.lineJoin = .round
        }
        [olderLines, olderDots, newestLine, newestDot, endDot].forEach(layer.addSublayer)

        isAccessibilityElement = true
        accessibilityLabel = "ローマ字キーボード。1 本の指でなぞります。途中で離れても、続きからなぞれます。"
        accessibilityTraits = .allowsDirectInteraction
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) は使わない") }

    // MARK: 指の動き

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard tracking == nil, let touch = touches.first else { return }
        let p = touch.location(in: self)
        if let key = geometry.functionKey(at: p) {
            tracking = .key(touch, key)
            setNeedsDisplay()
            delegate?.canvasPressed(key)
        } else {
            tracking = .stroke(touch)
            delegate?.canvasStrokeBegan(at: touch.timestamp)
            delegate?.canvasStrokeMoved(to: [sample(touch)])
        }
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard case .stroke(let touch)? = tracking, touches.contains(touch) else { return }
        delegate?.canvasStrokeMoved(to: samples(touch, event))
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) { finish(touches, event, type: "up") }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) { finish(touches, event, type: "cancel") }

    private func finish(_ touches: Set<UITouch>, _ event: UIEvent?, type: String) {
        switch tracking {
        case .stroke(let touch)? where touches.contains(touch):
            tracking = nil
            if type == "up" { delegate?.canvasStrokeMoved(to: samples(touch, event)) }
            delegate?.canvasStrokeEnded(type: type, at: touch.timestamp)
        case .key(let touch, let key)? where touches.contains(touch):
            tracking = nil
            setNeedsDisplay()
            delegate?.canvasReleased(key)
        default:
            break
        }
    }

    /// 画面の更新の間にたまった点も、全部取り出す（指の位置は、画面の更新より細かく届くことがある）。
    private func samples(_ touch: UITouch, _ event: UIEvent?) -> [(x: Double, y: Double, time: TimeInterval)] {
        (event?.coalescedTouches(for: touch) ?? [touch]).map(sample)
    }

    private func sample(_ touch: UITouch) -> (x: Double, y: Double, time: TimeInterval) {
        let p = geometry.keyUnits(touch.location(in: self))
        return (p.x, p.y, touch.timestamp)
    }

    // MARK: 描画

    /// 線を描き直す。前の線は薄く、いちばん新しい線は濃く、終わりは橙の点にする。
    func show(_ strokes: [StrokeRecord]) {
        let trace = Palette.trace.resolvedColor(with: traitCollection)
        olderLines.strokeColor = trace.withAlphaComponent(0.38).cgColor
        newestLine.strokeColor = trace.withAlphaComponent(0.85).cgColor
        olderDots.fillColor = trace.withAlphaComponent(0.5).cgColor
        newestDot.fillColor = trace.cgColor
        endDot.fillColor = Palette.traceEnd.resolvedColor(with: traitCollection).cgColor

        let g = geometry
        let lines = strokes.map { $0.points.map { g.point(x: $0[0], y: $0[1]) } }.filter { !$0.isEmpty }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        let width = max(3, g.keyPitch * 0.12)
        olderLines.lineWidth = width
        newestLine.lineWidth = width
        olderLines.path = Self.path(of: lines.dropLast())
        newestLine.path = Self.path(of: lines.suffix(1))
        olderDots.path = Self.dots(at: lines.dropLast().map { $0[0] }, radius: g.keyPitch * 0.08)
        newestDot.path = Self.dots(at: lines.suffix(1).map { $0[0] }, radius: g.keyPitch * 0.08)
        endDot.path = Self.dots(at: lines.suffix(1).map { $0[$0.count - 1] }, radius: g.keyPitch * 0.15)
    }

    private static func path(of lines: some Sequence<[CGPoint]>) -> CGPath {
        let path = CGMutablePath()
        for line in lines { path.addLines(between: line) }
        return path
    }

    private static func dots(at points: [CGPoint], radius: CGFloat) -> CGPath {
        let path = CGMutablePath()
        for p in points { path.addEllipse(in: CGRect(x: p.x - radius, y: p.y - radius, width: radius * 2, height: radius * 2)) }
        return path
    }

    override func draw(_ rect: CGRect) {
        let g = geometry
        let letterFont = UIFont.systemFont(ofSize: (KeyboardGeometry.keyHeight * 0.56).rounded())
        for key in KeyboardGeometry.letterKeys {
            let frame = g.frame(of: key)
            drawKey(frame, pressed: false)
            drawLabel(key.letter == "-" ? "−" : String(key.letter), font: letterFont, in: frame)
        }
        for key in FunctionKey.allCases {
            guard let frame = g.frame(of: key) else { continue }
            if key == .chevron {
                drawLabel(g.chevronLabel ?? "", font: .systemFont(ofSize: 40, weight: .light), color: Palette.faint, in: frame)
                continue
            }
            drawKey(frame, pressed: isPressed(key))
            switch key {
            case .shift: drawSymbol("shift", in: frame)
            case .delete: drawSymbol("delete.left", in: frame)
            case .numbers: drawLabel("123", font: .systemFont(ofSize: 17), in: frame)
            case .globe: drawSymbol("globe", in: frame)
            case .space: drawSpaceLabel(in: frame)
            case .enter:
                if hasPending { drawLabel("確定", font: .systemFont(ofSize: 17, weight: .semibold), in: frame) } else { drawSymbol("return", in: frame) }
            case .chevron: break
            }
        }
    }

    private func isPressed(_ key: FunctionKey) -> Bool {
        if case .key(_, let pressed)? = tracking { return pressed == key }
        return false
    }

    private func drawKey(_ frame: CGRect, pressed: Bool) {
        (pressed ? Palette.keyPressed : Palette.key).setFill()
        UIBezierPath(roundedRect: frame, cornerRadius: 8).fill()
    }

    private func drawLabel(_ text: String, font: UIFont, color: UIColor = Palette.label, in frame: CGRect) {
        let s = NSAttributedString(string: text, attributes: [.font: font, .foregroundColor: color])
        let size = s.size()
        s.draw(at: CGPoint(x: frame.midX - size.width / 2, y: frame.midY - size.height / 2))
    }

    /// 空白のキーは、右下に小さく「あ」。確定を待っている文があるときは「次の候補」。
    private func drawSpaceLabel(in frame: CGRect) {
        if hasPending { return drawLabel("次の候補", font: .systemFont(ofSize: 17), in: frame) }
        let s = NSAttributedString(string: "あ", attributes: [.font: UIFont.systemFont(ofSize: 15), .foregroundColor: Palette.faint])
        let size = s.size()
        s.draw(at: CGPoint(x: frame.maxX - size.width - 10, y: frame.maxY - size.height - 4))
    }

    private func drawSymbol(_ name: String, in frame: CGRect) {
        let config = UIImage.SymbolConfiguration(pointSize: 19, weight: .regular)
        guard let image = UIImage(systemName: name, withConfiguration: config)?.withTintColor(Palette.label, renderingMode: .alwaysOriginal) else { return }
        image.draw(at: CGPoint(x: frame.midX - image.size.width / 2, y: frame.midY - image.size.height / 2))
    }
}

/// 暗い画面の色は、本人の iPhone（ダークモード）の画面写真と、Web の収集画面に合わせる。
/// 明るい画面の色は、iOS 27 の標準のキーボードに合わせる（周りの OS の部分と色がつながるように）。
enum Palette {
    static let background = adaptive(dark: 0x232323, light: 0xE2E3E8)
    static let key = adaptive(dark: 0x464646, light: 0xFFFFFF)
    static let keyPressed = adaptive(dark: 0x6A6A6A, light: 0xC6C8CF)
    static let label = adaptive(dark: 0xFFFFFF, light: 0x000000)
    static let faint = adaptive(dark: 0xA8A8A8, light: 0x5F6168)
    static let accent = adaptive(dark: 0x48D6B4, light: 0x006E62)
    static let onAccent = adaptive(dark: 0x000000, light: 0xFFFFFF)
    static let trace = adaptive(dark: 0x48D6B4, light: 0x1FA98A)
    static let traceEnd = adaptive(dark: 0xFF8A3D, light: 0xF0701A)

    private static func adaptive(dark: Int, light: Int) -> UIColor {
        UIColor { $0.userInterfaceStyle == .dark ? color(dark) : color(light) }
    }

    private static func color(_ rgb: Int) -> UIColor {
        UIColor(red: CGFloat(rgb >> 16 & 0xFF) / 255, green: CGFloat(rgb >> 8 & 0xFF) / 255, blue: CGFloat(rgb & 0xFF) / 255, alpha: 1)
    }
}
