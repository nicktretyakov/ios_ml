#!/usr/bin/env bash
set -euo pipefail

unset SDKROOT
export IPHONEOS_DEPLOYMENT_TARGET=15.0

CRATE_NAME="superapp_core"
FRAMEWORK_NAME="SuperAppCore"
BUILD_DIR="target/xcframework_build"
OUTPUT_DIR="../ios/Frameworks"

echo "1. Очистка предыдущих сборок..."
rm -rf "${BUILD_DIR}"
rm -rf "${OUTPUT_DIR}/${FRAMEWORK_NAME}.xcframework"
mkdir -p "${BUILD_DIR}/include"
mkdir -p "${BUILD_DIR}/sim-universal"
mkdir -p "${OUTPUT_DIR}"

echo "2. Генерация C-заголовка через cbindgen..."
cbindgen --config cbindgen.toml --crate "${CRATE_NAME}" --output "${BUILD_DIR}/include/${CRATE_NAME}.h"

cat <<EOF > "${BUILD_DIR}/include/module.modulemap"
module ${FRAMEWORK_NAME}FFI {
    header "${CRATE_NAME}.h"
    export *
}
EOF

echo "3. Компиляция для iOS устройств (arm64)..."
cargo build --release --target aarch64-apple-ios

echo "4. Компиляция для iOS симуляторов (arm64 + x86_64)..."
cargo build --release --target aarch64-apple-ios-sim
cargo build --release --target x86_64-apple-ios

echo "5. Объединение библиотек симулятора через lipo..."
lipo -create \
    "target/aarch64-apple-ios-sim/release/lib${CRATE_NAME}.a" \
    "target/x86_64-apple-ios/release/lib${CRATE_NAME}.a" \
    -output "${BUILD_DIR}/sim-universal/lib${CRATE_NAME}.a"

echo "6. Создание ${FRAMEWORK_NAME}.xcframework..."
xcodebuild -create-xcframework \
    -library "target/aarch64-apple-ios/release/lib${CRATE_NAME}.a" \
    -headers "${BUILD_DIR}/include" \
    -library "${BUILD_DIR}/sim-universal/lib${CRATE_NAME}.a" \
    -headers "${BUILD_DIR}/include" \
    -output "${OUTPUT_DIR}/${FRAMEWORK_NAME}.xcframework"

echo "✅ Готово! Пакет создан по пути: ${OUTPUT_DIR}/${FRAMEWORK_NAME}.xcframework"
