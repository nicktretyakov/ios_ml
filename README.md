# SuperApp (Pure Rust ML + FFI + Actix-web + SwiftUI)

Полностью нативный Rust-стек без зависимостей от Python и Core ML.

## Порядок запуска

### 1. Обучение модели на Rust (Candle)
```bash
cd ml_trainer
cargo run --release
```
В папке `ml_trainer/exported_model/` появятся 4 файла:
- `model.safetensors`
- `config.json`
- `vocab.json`
- `stickers.json`

### 2. Сборка XCFramework для iOS
```bash
rustup target add aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios
cargo install cbindgen

cd ../rust_core
chmod +x build_xcframework.sh
./build_xcframework.sh
```
Пакет появится по пути `ios/Frameworks/SuperAppCore.xcframework`.

### 3. Запуск iOS-приложения в Xcode
1. Создайте iOS App проект `SuperApp` (SwiftUI) внутри `ios/`.
2. Добавьте файлы из `ios/SuperApp/` (`Message.swift`, `RustCoreBridge.swift`, `ContentView.swift`).
3. Перетащите в проект `ios/Frameworks/SuperAppCore.xcframework` (выберите **Do Not Embed**).
4. Перетащите в проект 4 файла из `ml_trainer/exported_model/` (отметьте **Add to targets: SuperApp**).
5. Нажмите `Cmd + R`.

### 4. Запуск сервера Actix-web
```bash
cd backend
cargo run
```
