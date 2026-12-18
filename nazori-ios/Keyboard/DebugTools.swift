#if DEBUG
import Foundation
import os

/// 開発用：このキーボードが使っているメモリと、上限。上の帯の文字を長押しすると出る。
/// 上限は「使用中＋残り」で求める。シミュレータには上限がないので、実機で見る。
enum MemoryReport {
    static func text() -> String {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return "メモリを読めません" }
        let mb = 1024.0 * 1024.0
        let used = Double(info.phys_footprint) / mb
        let left = Double(os_proc_available_memory()) / mb
        return left > 0
            ? String(format: "メモリ %.1f MB（上限 %.0f MB）", used, used + left)
            : String(format: "メモリ %.1f MB（上限は実機で）", used)
    }
}

/// 開発用：メモリと時間の数字だけを、キーボード自身の置き場所に残す（最後の 200 行）。線も文も書かない。
enum MeterLog {
    static func write(_ line: String) {
        guard let folder = try? FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true) else { return }
        let file = folder.appendingPathComponent("meter.txt")
        let old = (try? String(contentsOf: file, encoding: .utf8))?.split(separator: "\n").suffix(199).joined(separator: "\n") ?? ""
        try? (old + "\n" + Date().formatted(date: .omitted, time: .standard) + " " + line).write(to: file, atomically: true, encoding: .utf8)
    }
}

#if targetEnvironment(simulator)
/// 開発用：シミュレータでだけ、最後に確定した 1 回分をキーボード自身の置き場所に書く（毎回上書き）。
/// 実機では、なぞった内容をファイルに残さない。
enum DebugDump {
    static func write(_ input: ConfirmedInput) {
        do {
            let folder = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(input).write(to: folder.appendingPathComponent("last_input.json"))
        } catch {
            Logger(subsystem: "dev.nazori", category: "dump").error("記録を書けない: \(error)")
        }
    }
}
#endif
#endif
