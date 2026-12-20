import SwiftUI

/// 固定した例文で、キーボードと同じ訂正候補・プレビュー・取り消しを試す。
/// 入力欄や履歴には触れず、計測値はこの画面を閉じると消える。
struct CorrectionPractice: View {
    private struct Example {
        let goal: String
        let choices: [Reading]
    }

    private static let examples = [
        Example(goal: "私は電車で行きます", choices: [
            Reading(kana: "ワタシガデンシャデイキマス", text: "私が電車で行きます")
        ]),
        Example(goal: "今日は風が強い", choices: [
            Reading(kana: "キョウハカゼハツヨイ", text: "今日は風は強い")
        ]),
        Example(goal: "紙を切ってください", choices: [
            Reading(kana: "カミヲキテクダサイ", text: "紙を来てください"),
            Reading(kana: "カミヲキッテクダサイ", text: "紙を切ってください")
        ])
    ]
    @State private var index = 0
    @State private var conversion = Conversion()
    @State private var showingEdits = false
    @State private var started: TimeInterval?
    @State private var elapsed: TimeInterval?
    @State private var operations = 0

    private var example: Example { Self.examples[index] }

    var body: some View {
        Form {
            Section {
                Text(example.goal).font(.title3.weight(.medium))
                if started == nil {
                    Button("練習を始める") { start() }
                }
            } header: {
                Text("お手本  \(index + 1) / \(Self.examples.count)")
            } footer: {
                Text("「直す」で場所を選び、お手本と同じ文にしてから確定します。開始から確定までの時間と操作数をこの画面だけに表示します。")
            }
            if let current = conversion.current {
                Section(elapsed == nil ? "確定前の文" : "確定した文") {
                    Text(current.text).font(.title3).underline(elapsed == nil)
                    if elapsed == nil && !showingEdits {
                        if conversion.hasCorrection {
                            Button("戻す") {
                                operations += 1
                                conversion.undoCorrection()
                            }
                            Button("確定") {
                                guard let started else { return }
                                operations += 1
                                elapsed = ProcessInfo.processInfo.systemUptime - started
                            }
                        } else {
                            Button("直す") {
                                operations += 1
                                showingEdits = true
                            }
                        }
                    }
                }
                if showingEdits {
                    Section("直す場所を選ぶ") {
                        ForEach(conversion.corrections, id: \.text) { edit in
                            Button(edit.label) {
                                let seq = conversion.seq
                                if conversion.preview(edit, seq: seq) {
                                    operations += 1
                                    showingEdits = false
                                }
                            }
                        }
                        Button("閉じる", role: .cancel) {
                            operations += 1
                            showingEdits = false
                        }
                    }
                }
                if let elapsed {
                    Section("結果") {
                        let hit = current.text == example.goal
                        Label(hit ? "お手本と一致しました" : "お手本と違う部分があります",
                              systemImage: hit ? "checkmark.circle" : "exclamationmark.circle")
                        Text("\(elapsed, specifier: "%.1f") 秒・\(operations) 操作")
                        Button("もう一度試す") { start() }
                        Button(index + 1 == Self.examples.count ? "最初の例文に戻る" : "次の例文へ") {
                            index = (index + 1) % Self.examples.count
                            conversion.clear()
                            started = nil
                            self.elapsed = nil
                        }
                    }
                }
            }
        }
        .navigationTitle("部分訂正の練習")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func start() {
        conversion.clear()
        let seq = conversion.request()
        _ = conversion.receive(.success(example.choices), seq: seq)
        showingEdits = false
        elapsed = nil
        operations = 0
        started = ProcessInfo.processInfo.systemUptime
    }
}
