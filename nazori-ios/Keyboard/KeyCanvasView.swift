import UIKit

protocol KeyCanvasViewDelegate: AnyObject {
    func canvasStrokeBegan(at time: TimeInterval)
    func canvasStrokeMoved(to points: [(x: Double, y: Double, time: TimeInterval)])
    /// key：触り始めた所の文字。ほとんど動かずに離したときは、その文字を打ったことになる。
    func canvasStrokeEnded(type: String, at time: TimeInterval, from key: String)
    func canvasPressed(_ key: FunctionKey)
    /// 文字以外のキーを押したまま、指が動いた。
    func canvasDragged(_ key: FunctionKey, to p: CGPoint)
    func canvasReleased(_ key: FunctionKey)
    /// 数字・記号・大文字のキーを押した。
    func canvasTyped(_ text: String)
}

/// キーの並びと、指のあとを追う線を描き、指の動きを受け取る画面。
///
/// 文字のキー（とその周り）から触り始めたら、なぞりの始まり。シフト・削除・下の段のキーから触り始めたら、ボタンとして扱う。
/// 数字・記号・大文字の画面では、文字のキーもボタンとして扱う。
/// なぞっている間は、どのキーの上を通っても線のまま。2 本目の指は無視する。
/// まだ動いていない指（打っているとき）なら、2 本目が触れた時点で離したことにする（両手で速く打つと、前の指が離れる前に次の指が触れる）。
final class KeyCanvasView: UIView {
    weak var delegate: KeyCanvasViewDelegate?

    var mode: KeyboardMode = .full { didSet { if mode != oldValue { setNeedsDisplay() } } }
    var showsGlobe = false { didSet { if showsGlobe != oldValue { setNeedsDisplay() } } }
    var page: KeyPage = .letters { didSet { if page != oldValue { setNeedsDisplay() } } }

    var geometry: KeyboardGeometry { KeyboardGeometry(mode: mode, width: bounds.width, showsGlobe: showsGlobe) }

    private enum Tracking {
        case stroke(UITouch, from: String)
        case key(UITouch, FunctionKey)
        case character(UITouch, String)
    }

    private var tracking: Tracking?
    private let trail = TrailLayer()
    /// 触ったばかりの文字のキー。指が動き始めるか、離れるまで、色を変える。
    private var touched: String? { didSet { if touched != oldValue { setNeedsDisplay() } } }
    private var origin = CGPoint.zero

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = Palette.touchable
        isMultipleTouchEnabled = true
        contentMode = .redraw
        clipsToBounds = true
        layer.addSublayer(trail)

        isAccessibilityElement = true
        accessibilityLabel = "ローマ字キーボード。1 文字ずつ打つか、1 本の指でなぞります。途中で離れても、続きからなぞれます。"
        accessibilityTraits = .allowsDirectInteraction
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) は使わない") }

    // MARK: 指の動き

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches.sorted(by: { $0.timestamp < $1.timestamp }) { begin(touch) }
    }

    private func begin(_ touch: UITouch) {
        switch tracking {
        case .stroke(let first, _)? where touched != nil: finish([first], nil, type: "up")
        case .stroke?: return
        case .key(let first, _)?, .character(let first, _)?: finish([first], nil, type: "up")
        case nil: break
        }
        let p = touch.location(in: self)
        if let key = geometry.functionKey(at: p) {
            tracking = .key(touch, key)
            setNeedsDisplay()
            delegate?.canvasPressed(key)
        } else if page != .letters {
            guard let key = nearestKey(to: p) else { return }
            tracking = .character(touch, key)
            touched = key
        } else {
            guard let key = nearestKey(to: p) else { return }
            tracking = .stroke(touch, from: key)
            origin = p
            touched = key
            trail.begin(at: p, time: touch.timestamp, color: Palette.trail.resolvedColor(with: traitCollection).cgColor)
            delegate?.canvasStrokeBegan(at: touch.timestamp)
            delegate?.canvasStrokeMoved(to: [sample(touch)])
        }
    }

    /// その位置にいちばん近い文字のキー（すき間を押しても、近い方のキーになる）。
    private func nearestKey(to p: CGPoint) -> String? {
        func distance(_ r: CGRect) -> CGFloat { hypot(max(r.minX - p.x, 0, p.x - r.maxX), max(r.minY - p.y, 0, p.y - r.maxY)) }
        return geometry.characterKeys(page).min { distance($0.frame) < distance($1.frame) }?.label
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        if case .key(let touch, let key)? = tracking, touches.contains(touch) { delegate?.canvasDragged(key, to: touch.location(in: self)) }
        guard case .stroke(let touch, _)? = tracking, touches.contains(touch) else { return }
        let g = geometry, p = g.keyUnits(touch.location(in: self)), o = g.keyUnits(origin)
        if hypot(p.x - o.x, p.y - o.y) >= StrokeRecord.smallestMove { touched = nil }
        for t in event?.coalescedTouches(for: touch) ?? [touch] { trail.move(to: t.location(in: self), time: t.timestamp) }
        delegate?.canvasStrokeMoved(to: samples(touch, event))
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) { finish(touches, event, type: "up") }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) { finish(touches, event, type: "cancel") }

    private func finish(_ touches: Set<UITouch>, _ event: UIEvent?, type: String) {
        switch tracking {
        case .stroke(let touch, let key)? where touches.contains(touch):
            tracking = nil
            touched = nil
            trail.end()
            if type == "up" { delegate?.canvasStrokeMoved(to: samples(touch, event)) }
            delegate?.canvasStrokeEnded(type: type, at: touch.timestamp, from: key)
        case .key(let touch, let key)? where touches.contains(touch):
            tracking = nil
            setNeedsDisplay()
            delegate?.canvasReleased(key)
        case .character(let touch, let key)? where touches.contains(touch):
            tracking = nil
            touched = nil
            if type == "up" { delegate?.canvasTyped(key) }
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

    override func draw(_ rect: CGRect) {
        let g = geometry
        let letterFont = UIFont.systemFont(ofSize: (KeyboardGeometry.keyHeight * 0.56).rounded())
        for (label, frame) in g.characterKeys(page) {
            drawKey(frame, pressed: label == touched)
            drawLabel(label == "-" ? "−" : label, font: letterFont, in: frame.offsetBy(dx: 0, dy: -1.5))
        }
        for key in FunctionKey.allCases {
            guard let frame = g.frame(of: key) else { continue }
            if key == .chevron {
                drawLabel(g.chevronLabel ?? "", font: .systemFont(ofSize: 40, weight: .light), color: Palette.faint, in: frame)
                continue
            }
            drawKey(frame, pressed: isPressed(key))
            switch key {
            case .shift:
                switch page {
                case .letters: drawSymbol("shift", in: frame)
                case .capitals: drawSymbol("shift.fill", in: frame)
                case .numbers: drawLabel("#+=", font: .systemFont(ofSize: 15), in: frame)
                case .symbols: drawLabel("123", font: .systemFont(ofSize: 15), in: frame)
                }
            case .delete: drawSymbol("delete.left", in: frame)
            case .numbers:
                let isLetters = page == .letters || page == .capitals
                drawLabel(isLetters ? "123" : "あいう", font: .systemFont(ofSize: isLetters ? 17 : 14), in: frame)
            case .emoji: drawSymbol("face.smiling", in: frame)
            case .globe: drawSymbol("globe", in: frame)
            case .space: drawSpaceLabel(in: frame)
            case .enter:
                drawSymbol("return", in: frame)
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

    /// 空白のキーは、右下に小さく「あ」。
    private func drawSpaceLabel(in frame: CGRect) {
        let s = NSAttributedString(string: "あ", attributes: [.font: UIFont.systemFont(ofSize: 11.5), .foregroundColor: Palette.hint])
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
    static let key = adaptive(dark: 0x464646, light: 0xFFFFFF)
    static let keyPressed = adaptive(dark: 0x6A6A6A, light: 0xC6C8CF)
    static let label = adaptive(dark: 0xFFFFFF, light: 0x000000)
    static let faint = adaptive(dark: 0xA8A8A8, light: 0x5F6168)
    static let hint = adaptive(dark: 0x8A8A8E, light: 0xBDBDC2)
    static let separator = adaptive(dark: 0x353535, light: 0xB0B0B4)
    static let chosen = adaptive(dark: 0x3C3C3F, light: 0xFFFFFF)
    static let menu = adaptive(dark: 0x2C2C2E, light: 0xFFFFFF)
    static let problem = adaptive(dark: 0xFF9F5A, light: 0xC2500A)
    /// 指のあとを追う線。下の文字が透けて見える。
    static let trail = UIColor { UIColor(red: 0.63, green: 0.64, blue: 0.685, alpha: $0.userInterfaceStyle == .dark ? 0.5 : 0.43) }
    /// ほとんど見えない色。完全に透明だと、キーボードではそこに触れない。
    static let touchable = UIColor { UIColor(white: $0.userInterfaceStyle == .dark ? 0 : 1, alpha: 0.01) }

    private static func adaptive(dark: Int, light: Int) -> UIColor {
        UIColor { $0.userInterfaceStyle == .dark ? color(dark) : color(light) }
    }

    private static func color(_ rgb: Int) -> UIColor {
        UIColor(red: CGFloat(rgb >> 16 & 0xFF) / 255, green: CGFloat(rgb >> 8 & 0xFF) / 255, blue: CGFloat(rgb & 0xFF) / 255, alpha: 1)
    }
}
