#!/bin/sh
# Build a self-contained, locally signed macOS application.
set -eu
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
mkdir -p target dist
scripts/models.sh
scripts/mlx.sh
cargo build --release --locked --bins -j "${CARGO_BUILD_JOBS:-2}"
work="$(mktemp -d "$PWD/target/bundle.XXXXXXXX")"
trap 'rm -rf "$work"' EXIT
app="$work/FnType.app"
contents="$app/Contents"
resources="$contents/Resources"
icons="$work/FnType.iconset"
mkdir -p "$contents/MacOS" "$resources/Models" "$icons"
install -m 755 target/release/fntype "$contents/MacOS/FnType"
install -m 644 assets/Info.plist "$contents/Info.plist"
version=$(plutil -extract CFBundleShortVersionString raw "$contents/Info.plist")
if test "$(target/release/fntype --version)" != "FnType $version"; then
    echo 'Версии в Cargo.toml и Info.plist различаются.' >&2
    exit 1
fi
plutil -lint "$contents/Info.plist" assets/entitlements.plist
mkdir -p "$resources/Models/gigaam-mlx" "$contents/Helpers" "$contents/Frameworks"
install -m 755 target/mlx/Helpers/rnnt-mlx "$contents/Helpers/"
install -m 755 target/mlx/Frameworks/*.dylib "$contents/Frameworks/"
for file in models/gigaam-mlx/weights.safetensors target/mlx/mlx/lib/mlx.metallib; do
    case "$file" in
        *.metallib) dest="$resources/mlx.metallib" ;;
        *) dest="$resources/Models/gigaam-mlx/weights.safetensors" ;;
    esac
    cp -c "$file" "$dest" || cp "$file" "$dest"
done
cp -R assets/licenses "$resources/Licenses"
target/release/fntype --render-ui target/ui
for n in 16 32 128 256 512; do
    sips --resampleHeightWidth "$n" "$n" target/ui/icon.png --out "$icons/icon_${n}x${n}.png" >/dev/null
    sips --resampleHeightWidth "$((n*2))" "$((n*2))" target/ui/icon.png --out "$icons/icon_${n}x${n}@2x.png" >/dev/null
done
iconutil -c icns -o "$resources/FnType.icns" "$icons"
scripts/signing.sh sign "$app"
if test -e dist/FnType.app; then
    test "$(plutil -extract CFBundleIdentifier raw dist/FnType.app/Contents/Info.plist)" = dev.mist.FnType
    mv dist/FnType.app "$work/previous.app"
fi
mv "$app" dist/
echo "Готово — $PWD/dist/FnType.app"
