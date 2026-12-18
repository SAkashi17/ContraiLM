import UIKit

/// 指のあとを追う線。指の所が太く、古い所ほど細くなって消える（iOS の標準のなぞり入力の見え方に合わせる。太さ・色・消える速さは、標準を録画して測った）。
final class TrailLayer: CAShapeLayer {
    private static let width: CGFloat = 20
    private static let lifetime: TimeInterval = 0.28
    /// 指を離したあと、全部消えるまで。
    private static let fade: TimeInterval = 0.42

    private var points: [(position: CGPoint, time: TimeInterval)] = []
    private var isTouching = false
    private var liftedAt: TimeInterval = 0
    private var link: CADisplayLink?

    func begin(at p: CGPoint, time: TimeInterval, color: CGColor) {
        withoutAnimation { fillColor = color }
        points = [(p, time)]
        isTouching = true
        guard link == nil else { return }
        let link = CADisplayLink(target: Target(self), selector: #selector(Target.tick))
        link.add(to: .main, forMode: .common)
        self.link = link
    }

    func move(to p: CGPoint, time: TimeInterval) {
        if isTouching { points.append((p, time)) }
    }

    func end() {
        isTouching = false
        liftedAt = CACurrentMediaTime()
    }

    /// 点の古さ（秒）。指を離したあとは、ゆっくり進める。
    private func age(of time: TimeInterval) -> TimeInterval {
        let now = CACurrentMediaTime()
        return isTouching ? now - time : max(0, liftedAt - time) + (now - liftedAt) * Self.lifetime / Self.fade
    }

    private func update() {
        let finger = isTouching ? points.last : nil          // 指の所は、止まっていても消さない
        points.removeAll { age(of: $0.time) > Self.lifetime }
        if points.isEmpty, let finger { points = [finger] }
        guard !points.isEmpty else {
            withoutAnimation { path = nil }
            link?.invalidate()
            link = nil
            return
        }
        // 円と、円の間を埋める四角をつなげて、1 つの形として塗る（重なった所が濃くならない）
        let shape = CGMutablePath()
        var last: (center: CGPoint, radius: CGFloat)?
        for (i, p) in points.enumerated() {
            let age = isTouching && i == points.count - 1 ? 0 : age(of: p.time)
            let radius = Self.width / 2 * max(0, 1 - age / Self.lifetime)
            shape.addEllipse(in: CGRect(x: p.position.x - radius, y: p.position.y - radius, width: radius * 2, height: radius * 2))
            if let last { Self.addLink(from: last, to: (p.position, radius), in: shape) }
            last = (p.position, radius)
        }
        withoutAnimation { path = shape }
    }

    private func withoutAnimation(_ change: () -> Void) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        change()
        CATransaction.commit()
    }

    private static func addLink(from a: (center: CGPoint, radius: CGFloat), to b: (center: CGPoint, radius: CGFloat), in path: CGMutablePath) {
        let dx = b.center.x - a.center.x, dy = b.center.y - a.center.y, length = hypot(dx, dy)
        guard length > 0.01 else { return }
        let nx = -dy / length, ny = dx / length
        // 円と同じ向きに回る順（逆向きだと、重なった所が抜ける）
        path.addLines(between: [
            CGPoint(x: a.center.x - nx * a.radius, y: a.center.y - ny * a.radius), CGPoint(x: b.center.x - nx * b.radius, y: b.center.y - ny * b.radius),
            CGPoint(x: b.center.x + nx * b.radius, y: b.center.y + ny * b.radius), CGPoint(x: a.center.x + nx * a.radius, y: a.center.y + ny * a.radius),
        ])
        path.closeSubpath()
    }

    /// CADisplayLink は相手をつかんだままにするので、間に 1 つはさむ。
    private final class Target {
        weak var layer: TrailLayer?
        init(_ layer: TrailLayer) { self.layer = layer }
        @objc func tick(_ link: CADisplayLink) { if let layer { layer.update() } else { link.invalidate() } }
    }
}
