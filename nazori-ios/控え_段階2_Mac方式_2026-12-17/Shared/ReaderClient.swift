import Foundation

/// サーバーが返す読み取りの結果。
struct ReadResult: Decodable, Equatable {
    struct Candidate: Decodable, Equatable {
        let reading, surface: String
    }

    /// 線ごとの、読み取り部だけで読んだローマ字。
    let romaji: [String]
    /// 文の候補。点数の高い順。
    let cands: [Candidate]
    let ms: Int

    /// 画面に出す文。同じ文は 1 つにまとめる。
    var texts: [String] {
        var seen = Set<String>()
        return cands.map(\.surface).filter { !$0.isEmpty && seen.insert($0).inserted }
    }
}

enum ReaderError: Error, Equatable {
    case noFullAccess           // 設定で「フルアクセス」が許されていないので、通信できない
    case unreachable            // サーバーに届かない
    case refused(String)        // サーバーが断った（理由つき）
    case outdated               // もっと新しい線が届いたので、サーバーが計算をやめた

    var message: String {
        switch self {
        case .noFullAccess: "設定で「フルアクセスを許可」を入れると読み取れます"
        case .unreachable: "Mac につながりません。同じ Wi-Fi か確かめてください"
        case .refused(let reason): reason
        case .outdated: ""
        }
    }
}

/// なぞった線を Mac のサーバー（server/serve.py）に送り、文の候補を受け取る。
final class ReaderClient {
    private struct Body: Encodable {
        let layout: String
        let client: String
        let seq: Int
        let strokes: [[[Double]]]
    }

    private struct Refusal: Decodable { let detail: String }

    private let client = UUID().uuidString
    private let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral       // 送った中身を、端末に残さない
        config.timeoutIntervalForRequest = 10
        config.waitsForConnectivity = false
        return URLSession(configuration: config)
    }()

    /// seq は、新しいほど大きい番号。新しい番号が届くと、サーバーは前の計算をやめる。
    func read(_ strokes: [StrokeRecord], seq: Int) async -> Result<ReadResult, ReaderError> {
        let body = Body(layout: KeyboardGeometry.layoutName, client: client, seq: seq, strokes: strokes.map(\.points))
        var request = Self.request(path: "/api/read")
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = try? JSONEncoder().encode(body)
        return await send(request).flatMap { data in
            guard let result = try? JSONDecoder().decode(ReadResult.self, from: data) else { return .failure(.refused("返事を読めませんでした")) }
            return .success(result)
        }
    }

    /// つながるか、合言葉が合っているかだけを確かめる。
    func ping() async -> ReaderError? {
        if case .failure(let error) = await send(Self.request(path: "/api/ping")) { return error }
        return nil
    }

    private func send(_ request: URLRequest) async -> Result<Data, ReaderError> {
        guard let (data, response) = try? await session.data(for: request), let http = response as? HTTPURLResponse else { return .failure(.unreachable) }
        switch http.statusCode {
        case 200: return .success(data)
        case 409: return .failure(.outdated)
        default:
            let reason = (try? JSONDecoder().decode(Refusal.self, from: data))?.detail
            return .failure(.refused(reason ?? "Mac 側の誤り（\(http.statusCode)）"))
        }
    }

    private static func request(path: String) -> URLRequest {
        var parts = URLComponents()
        parts.scheme = "http"
        parts.host = ServerAddress.host
        parts.port = ServerAddress.port
        parts.path = path
        var request = URLRequest(url: parts.url!)
        request.setValue(ServerAddress.key, forHTTPHeaderField: "x-key")
        return request
    }
}
