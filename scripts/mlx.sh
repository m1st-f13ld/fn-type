#!/bin/sh
# Extract only the native Apple MLX SDK. No Python or package manager at runtime.
set -eu
cd "$(dirname "$0")/.."
test "$(uname -m)" = arm64 || { echo 'Для MLX нужен Mac с Apple Silicon.' >&2; exit 1; }
os=$(sw_vers -productVersion | cut -d. -f1)
if test "$os" -ge 27; then
    min=27
    path=e6/a0/07d860dc4c2a7502c8620a454975095e5423c3fa5686d9cbf69cb9698a11
    digest=badd3decd5bbd9ddd905a6f35e5ac6111a72a43294acd0679b5414ab9dafc6e0
elif test "$os" -ge 15; then
    min=15
    path=40/38/cf323af2368b4475c7d61fec941e39c7d70f5c0f1d2908abbb3ee32209a7
    digest=fa23fed91f314ab5582aafc3aef731d16b4f0ac311322363fa604817cdbaa193
else
    echo 'Для готовой библиотеки MLX 0.33 нужна macOS 15 или новее.' >&2
    exit 1
fi
dir=target/mlx
mkdir -p "$dir/Helpers" "$dir/Frameworks"
wheel="mlx_metal-0.33.0-py3-none-macosx_${min}_0_arm64.whl"
if ! test -f "$dir/$wheel"; then
    tmp=$(mktemp "$dir/.download.XXXXXXXX")
    trap 'rm -f "$tmp"' EXIT
    curl -fsSL --retry 3 --connect-timeout 15 --max-time 600 \
        "https://files.pythonhosted.org/packages/$path/$wheel" -o "$tmp"
    printf '%s  %s\n' "$digest" "$tmp" | shasum -a 256 -c -
    mv "$tmp" "$dir/$wheel"
fi
printf '%s  %s\n' "$digest" "$dir/$wheel" | shasum -a 256 -c -
unzip -oq "$dir/$wheel" 'mlx/include/*' 'mlx/lib/*.dylib' 'mlx/lib/mlx.metallib' -d "$dir"
cp "$dir"/mlx/lib/*.dylib "$dir/Frameworks/"
xcrun clang++ -std=c++20 -O3 -Wall -Wextra -Werror -mmacosx-version-min="$min.0" \
    -isystem "$dir/mlx/include" src/gigaam/mlx.cpp -L"$dir/Frameworks" -lmlx \
    -Wl,-rpath,@executable_path/../Frameworks -o "$dir/Helpers/rnnt-mlx"
