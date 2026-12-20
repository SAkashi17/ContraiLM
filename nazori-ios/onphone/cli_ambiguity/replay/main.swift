import Foundation

// 候補の生成と正解の照合は分離する。実際の未確定状態に対して訂正と取り消しを再生する。
struct Input: Decodable {
    let cands: [[String]]
    let surface: String
    let particle: Bool
}
struct Replay: Encodable {
    let top, menu, edited, particle: Bool
    let rank, choices: Int
}

func replay(_ sample: Input) -> Replay {
    var found = sample.cands.map { Reading(kana: $0[0], text: $0[1]) }
    let kana = found.first!.kana
    let hira = kana.applyingTransform(.hiraganaToKatakana, reverse: true)!
    found += [hira, kana].map { Reading(kana: kana, text: $0) }
    var seen = Set<String>()
    let visible = found.filter { !$0.text.isEmpty && seen.insert($0.text).inserted }
    var state = Conversion()
    let seq = state.request()
    precondition(state.receive(.success(visible), seq: seq))
    let initial = state
    let edits = state.corrections
    let results = edits.map { edit -> String in
        precondition(state.preview(edit, seq: seq))
        let value = state.current!.text
        state.undoCorrection()
        precondition(initial == state)
        return value
    }
    let goal = sample.surface
    return Replay(top: initial.current?.text == goal, menu: visible.contains { $0.text == goal },
                  edited: results.contains(goal), particle: sample.particle,
                  rank: results.firstIndex(of: goal).map { $0 + 1 } ?? 0, choices: results.count)
}

let data = try JSONDecoder().decode([Input].self, from: FileHandle.standardInput.readDataToEndOfFile())
FileHandle.standardOutput.write(try JSONEncoder().encode(data.map(replay)))
