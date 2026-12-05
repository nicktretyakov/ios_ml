import SwiftUI

struct ContentView: View {
    @StateObject private var stickerService = RustStickerService()
    @State private var messageText = ""
    @State private var chatLog: [String] = []

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Text("SuperApp (Pure Rust ML)")
                    .font(.headline)
                Spacer()
                Circle()
                    .fill(stickerService.isModelReady ? Color.green : Color.red)
                    .frame(width: 10, height: 10)
            }
            .padding(.horizontal)

            List(chatLog, id: \.self) { item in
                Text(item)
                    .font(.subheadline)
            }

            if !stickerService.topPredictions.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 10) {
                        ForEach(stickerService.topPredictions) { item in
                            Button {
                                sendSticker(item.sticker_id)
                            } label: {
                                VStack(spacing: 4) {
                                    Text(item.sticker_id)
                                        .font(.headline)
                                    Text("\(Int(item.confidence * 100))%")
                                        .font(.caption2)
                                        .foregroundColor(.secondary)
                                }
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                .background(Color.blue.opacity(0.12))
                                .cornerRadius(12)
                            }
                        }
                    }
                    .padding(.horizontal)
                }
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            HStack {
                TextField("Введите сообщение...", text: $messageText)
                    .textFieldStyle(.roundedBorder)
                    .onChange(of: messageText) { _, newValue in
                        Task {
                            await stickerService.recommend(for: newValue)
                        }
                    }

                Button("Отправить") {
                    sendMessage()
                }
                .buttonStyle(.borderedProminent)
                .disabled(messageText.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            .padding()
        }
        .animation(.easeInOut(duration: 0.2), value: stickerService.topPredictions.count)
    }

    private func sendMessage() {
        let msg = Message(id: chatLog.count + 1, content: messageText, sender: "User")
        if let processed = RustCoreBridge.processMessage(msg) {
            chatLog.append(processed)
        }
        messageText = ""
        stickerService.topPredictions = []
    }

    private func sendSticker(_ stickerId: String) {
        chatLog.append("Отправлен стикер: [\(stickerId)]")
        messageText = ""
        stickerService.topPredictions = []
    }
}
