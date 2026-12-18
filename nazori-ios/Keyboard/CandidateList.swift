import UIKit

/// 候補の帯とキーの場所に広がる一覧。候補と、顔文字に使う。長い文が多いときは列を減らす。
final class CandidateList: UIView {
    private static let rowHeight: CGFloat = 45

    private let scroll = UIScrollView()
    private var buttons: [UIButton] = []
    private var lines: [UIView] = []
    private var columns = 1

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = Palette.touchable
        addSubview(scroll)
        if #available(iOS 26.0, *) {
            for edge in [scroll.topEdgeEffect, scroll.bottomEdgeEffect, scroll.leftEdgeEffect, scroll.rightEdgeEffect] { edge.isHidden = true }
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) は使わない") }

    func show(_ items: [String], fontSize: CGFloat = 18.3, onSelect: @escaping (Int) -> Void) {
        (buttons + lines).forEach { $0.removeFromSuperview() }
        let font = UIFont.systemFont(ofSize: fontSize)
        let widest = items.map { ($0 as NSString).size(withAttributes: [.font: font]).width }.max() ?? 0
        columns = max(1, min(8, Int(bounds.width / (widest + 22))))
        buttons = items.enumerated().map { i, text in
            let b = UIButton(type: .system, primaryAction: UIAction { _ in onSelect(i) })
            b.setTitle(text, for: .normal)
            b.setTitleColor(Palette.label, for: .normal)
            b.titleLabel?.font = font
            b.titleLabel?.adjustsFontSizeToFitWidth = true
            b.titleLabel?.minimumScaleFactor = 0.6
            scroll.addSubview(b)
            return b
        }
        lines = stride(from: columns, to: items.count, by: columns).map { _ in
            let line = UIView()
            line.backgroundColor = Palette.separator.withAlphaComponent(0.5)
            scroll.addSubview(line)
            return line
        }
        scroll.contentOffset = .zero
        setNeedsLayout()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        scroll.frame = bounds
        let width = bounds.width / CGFloat(columns)
        for (i, b) in buttons.enumerated() {
            b.frame = CGRect(x: CGFloat(i % columns) * width + 8, y: CGFloat(i / columns) * Self.rowHeight, width: width - 16, height: Self.rowHeight)
        }
        for (i, line) in lines.enumerated() { line.frame = CGRect(x: 0, y: CGFloat(i + 1) * Self.rowHeight - 0.5, width: bounds.width, height: 0.5) }
        scroll.contentSize = CGSize(width: bounds.width, height: CGFloat((buttons.count + columns - 1) / columns) * Self.rowHeight)
    }
}
