#!/bin/sh
# Purely local integration fixtures. No physical keys, live input or general pasteboard access.
set -eu
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
bin="${1:-dist/FnType.app/Contents/MacOS/FnType}"
if ! test -x "$bin"; then
    scripts/build.sh
fi
scripts/models.sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
temp="$(mktemp -d "$PWD/target/verification.XXXXXXXX")"
trap 'rm -rf "$temp"' EXIT
say -v Milena -r 175 -o "$temp/ru.aiff" 'Привет! Это проверка голосового ввода. Мне нужно напечатать этот текст в открытом окне.'
say -v Samantha -o "$temp/en.aiff" 'Please make a note about the meeting tomorrow morning at ten.'
afconvert -f WAVE -d LEI16@48000 -c 2 "$temp/ru.aiff" "$temp/ru.wav"
afconvert -f WAVE -d LEI16@16000 -c 1 "$temp/en.aiff" "$temp/en.wav"
# These short replies are valid speech, including the words that the model
# sometimes emits on room noise. Keep the test independent of punctuation.
say -v Milena -r 165 -o "$temp/yes.aiff" 'Да.'
say -v Milena -r 165 -o "$temp/no.aiff" 'Нет.'
say -v Samantha -r 165 -o "$temp/okay.aiff" 'Okay.'
for word in yes no okay; do
    afconvert -f WAVE -d LEI16@16000 -c 1 "$temp/$word.aiff" "$temp/$word.wav"
done
"$bin" --transcribe gigaam "$temp/yes.wav" "$temp/no.wav" "$temp/okay.wav" >"$temp/replies"
sed -n '1p' "$temp/replies" | grep -i '^Да'
sed -n '2p' "$temp/replies" | grep -i '^Нет'
sed -n '3p' "$temp/replies" | grep -i '^Okay'
export FNTYPE_TEST_WAV="$temp/ru.wav"
cargo test --release --locked -- --include-ignored --test-threads=1
"$bin" --transcribe gigaam "$temp/ru.wav" >"$temp/final"
grep -qi 'голосового ввода' "$temp/final"
grep -qi 'открытом окне' "$temp/final"
"$bin" --replay gigaam "$temp/ru.wav" >"$temp/live"
cmp "$temp/final" "$temp/live"
"$bin" --test-field <"$temp/live"
"$bin" --transcribe gigaam "$temp/en.wav" "$temp/ru.wav" >"$temp/bilingual"
head -n 1 "$temp/bilingual" | grep -qi 'make a note'
tail -n 1 "$temp/bilingual" | cmp - "$temp/final"
printf '%s\n' 'На клавиатуре Fn 🌐. Проверка строки и эмодзи 🗣️.' | "$bin" --test-field
cat "$temp/bilingual"
echo 'Проверки FnType пройдены.'
