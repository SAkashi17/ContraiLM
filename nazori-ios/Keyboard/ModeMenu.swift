import UIKit

/// 「123」か顔のキーを長押しすると出る、キーボードの寄せ方を選ぶメニュー（左寄せ・標準・右寄せ）。
/// 長押ししたまま指を絵の上にすべらせて離すか、指を離してから絵を押して選ぶ。ほかの所を押すと閉じる。
final class ModeMenu: UIView {
    var onSelect: ((KeyboardMode) -> Void)?

    private static let choices: [(mode: KeyboardMode, symbol: String, label: String)] = [
        (.left, "keyboard.onehanded.left", "左寄せ"), (.full, "keyboard", "標準"), (.right, "keyboard.onehanded.right", "右寄せ"),
    ]
    private static let cell = CGSize(width: 62, height: 54)

    private let panel = UIView()
    private let cells: [UIImageView]
    private var current = KeyboardMode.full

    override init(frame: CGRect) {
        cells = Self.choices.map { UIImageView(image: UIImage(systemName: $0.symbol, withConfiguration: UIImage.SymbolConfiguration(pointSize: 23))) }
        super.init(frame: frame)
        backgroundColor = Palette.touchable
        panel.backgroundColor = Palette.menu
        panel.layer.cornerRadius = 13
        panel.layer.shadowOpacity = 0.28
        panel.layer.shadowRadius = 9
        panel.layer.shadowOffset = CGSize(width: 0, height: 2)
        panel.frame.size = CGSize(width: Self.cell.width * CGFloat(cells.count) + 8, height: Self.cell.height + 8)
        for (i, v) in cells.enumerated() {
            v.frame = CGRect(x: 4 + Self.cell.width * CGFloat(i), y: 4, width: Self.cell.width, height: Self.cell.height)
            v.contentMode = .center
            v.layer.cornerRadius = 10
            v.isAccessibilityElement = true
            v.accessibilityLabel = Self.choices[i].label
            v.accessibilityTraits = .button
            panel.addSubview(v)
        }
        addSubview(panel)
        isHidden = true
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) は使わない") }

    /// key：長押ししたキーの枠（この画面の座標）。
    func open(above key: CGRect, current: KeyboardMode) {
        self.current = current
        panel.frame.origin = CGPoint(x: min(max(4, key.minX), bounds.width - panel.frame.width - 4), y: key.minY - panel.frame.height - 8)
        highlight(nil)
        isHidden = false
    }

    func close() { isHidden = true }

    /// 指が乗っている絵の色を変える。指が絵の上になければ、いまの寄せ方の色を変える。
    func highlight(_ p: CGPoint?) {
        let chosen = p.flatMap(mode) ?? current
        for (v, c) in zip(cells, Self.choices) {
            v.backgroundColor = c.mode == chosen ? .systemBlue : .clear
            v.tintColor = c.mode == chosen ? .white : Palette.label
        }
    }

    func mode(at p: CGPoint) -> KeyboardMode? {
        let q = convert(p, to: panel)
        return cells.firstIndex { $0.frame.insetBy(dx: 0, dy: -4).contains(q) }.map { Self.choices[$0].mode }
    }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) { highlight(touches.first?.location(in: self)) }
    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) { highlight(touches.first?.location(in: self)) }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) { close() }
    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        let chosen = touches.first.flatMap { mode(at: $0.location(in: self)) }
        close()
        if let chosen { onSelect?(chosen) }
    }
}
