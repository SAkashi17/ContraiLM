import SwiftUI

@main
struct NazoriInputApp: App {
    var body: some Scene {
        WindowGroup {
            SetupView()
                #if DEBUG
                .onAppear { Bench.runIfAsked() }
                #endif
        }
    }
}
