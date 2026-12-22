import SwiftUI

struct CorrectionStudyView: View {
    @Environment(\.scenePhase) private var phase
    @State private var study = CorrectionStudy(reverse: Bool.random())

    private var now: TimeInterval { ProcessInfo.processInfo.systemUptime }

    private func act(_ action: CorrectionStudy.Action) {
        let previous = study.results.count
        study.perform(action, at: now)
        #if DEBUG
        if study.results.count > previous, let r = study.results.last,
           ProcessInfo.processInfo.arguments.contains("--measureCorrection") {
            // USB計測モードのみ。試行番号、条件、経過時間と操作数、正誤だけを出す。
            print("CORRECTION", previous, r.trial.card, r.trial.assisted ? 1 : 0,
                  r.seconds, r.count, r.usedEdit ? 1 : 0, r.success ? 1 : 0)
            fflush(stdout)
        }
        #endif
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if let trial = study.trial {
                    HStack {
                        Text("\(study.results.count + 1) / \(study.schedule.count)").monospacedDigit()
                        Spacer()
                        Text(trial.assisted ? "部分訂正あり" : "通常操作").bold()
                    }.foregroundStyle(.secondary)
                    ProgressView(value: Double(study.results.count), total: Double(study.schedule.count))
                    Text("お手本").font(.caption).foregroundStyle(.secondary)
                    Text(trial.example.goal).font(.title.bold())
                    if study.started == nil {
                        if let last = study.results.last {
                            Text(last.success ? "前の問題は正解です" : "前の問題はお手本と違いました")
                                .foregroundStyle(last.success ? Color.green : .orange)
                        }
                        Text("開始後に出る文をお手本どおりに直してください。正しい候補があればタップで確定できます。なければ ⌫ で消してローマ字で打ち直し、「確定」を押します。「直す」が出たら使っても構いません。")
                        Button("開始") { study.start(at: now) }
                            .buttonStyle(.borderedProminent).controlSize(.large).accessibilityIdentifier("begin")
                        Text("全12問。開始から確定までを計測します。途中でアプリを離れた問題はやり直します。")
                            .font(.footnote).foregroundStyle(.secondary)
                        if ProcessInfo.processInfo.arguments.contains("--measureCorrection") {
                            Text("USB計測中。設問番号、条件、秒数、操作数、訂正利用と正誤をMacに送ります。入力文字は送りません。")
                                .font(.footnote).foregroundStyle(.secondary)
                        }
                    } else {
                        Text("確定前").font(.caption).foregroundStyle(.secondary)
                        Text(study.text.isEmpty ? " " : study.text).font(.title2).underline()
                        if study.menu {
                            ForEach(Array(study.conversion.corrections.enumerated()), id: \.offset) { i, edit in
                                Button(edit.label) { act(.edit(i)) }.accessibilityIdentifier("edit-\(i)")
                            }
                            Button("閉じる") { act(.close) }
                        } else {
                            HStack {
                                if !study.typing {
                                    ForEach(Array(study.conversion.candidates.enumerated()), id: \.offset) { i, item in
                                        Button(item.text) { act(.candidate(i)) }.accessibilityIdentifier("pick-\(i)")
                                    }
                                    Spacer()
                                    if study.conversion.hasCorrection {
                                        Button("戻す") { act(.undo) }
                                    } else if trial.assisted {
                                        Button("直す") { act(.open) }.accessibilityIdentifier("fix")
                                    }
                                }
                            }.frame(minHeight: 44)
                            keyboard
                        }
                    }
                } else {
                    Text("比較結果").font(.title.bold()).accessibilityIdentifier("finished")
                    ForEach([false, true], id: \.self) { assisted in
                        let rows = study.results.filter { $0.trial.assisted == assisted }
                        let hits = rows.filter(\.success)
                        Text(assisted ? "部分訂正あり" : "通常操作").font(.headline)
                        Text("正解 \(hits.count) / \(rows.count)")
                        if !hits.isEmpty {
                            Text("正解時の平均  \(hits.map(\.seconds).reduce(0,+) / Double(hits.count), specifier: "%.2f") 秒・\(Double(hits.map(\.count).reduce(0,+)) / Double(hits.count), specifier: "%.1f") 操作")
                        }
                    }
                    Text("結果はこの画面を閉じると消えます。").font(.footnote)
                    Button("最初からもう一度") { study = CorrectionStudy(reverse: Bool.random()) }
                }
            }.padding()
        }
        .navigationTitle("訂正の比較").navigationBarTitleDisplayMode(.inline)
        .onChange(of: phase) { _, value in if value != .active { study.interrupt() } }
    }

    private var keyboard: some View {
        VStack(spacing: 6) {
            ForEach(["qwertyuiop","asdfghjkl","zxcvbnm"], id: \.self) { row in
                HStack(spacing: 3) {
                    ForEach(Array(row), id: \.self) { c in
                        Button { act(.key(c)) } label: {
                            Text(String(c)).frame(maxWidth: .infinity, minHeight: 44)
                                .background(Color(uiColor: .secondarySystemFill), in: RoundedRectangle(cornerRadius: 6))
                        }.buttonStyle(.plain).accessibilityIdentifier("key-\(c)")
                    }
                }.padding(.horizontal, CGFloat(10 - row.count) * 13)
            }
            HStack {
                Button("⌫  消す") { act(.delete) }.buttonStyle(.bordered).accessibilityIdentifier("del")
                Spacer()
                Button("確定") { act(.confirm) }.buttonStyle(.borderedProminent).accessibilityIdentifier("done")
            }.controlSize(.large)
        }
    }
}
