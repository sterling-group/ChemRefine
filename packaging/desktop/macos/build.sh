#!/bin/bash
# Run on a Mac of the target architecture. Build for testing with ad-hoc
# signatures by default. Release signing uses an existing unlocked keychain.
set -euo pipefail

die() { printf '%s\n' "$*" >&2; exit 1; }

[[ $# == 5 ]] || die 'Usage: build.sh PAYLOAD OUTPUT STEM {main|python} VERSION'
[[ $(uname -s) == Darwin ]] || die 'Build the disk image on macOS.'
here=$(cd "$(dirname "$0")" && pwd -P)
payload=$(cd "$1" && pwd -P)
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
stem=$3
[[ $stem =~ ^[A-Za-z0-9][A-Za-z0-9._+-]*$ ]] || die 'Invalid artifact name.'
case "$4" in
    main) name='ChemRefine'; identifier=org.quac88.chemrefine ;;
    python) name='ChemRefine Python'; identifier=org.quac88.chemrefine.python ;;
    *) die 'Unknown ChemRefine edition.' ;;
esac
[[ $5 =~ ^([0-9]+\.[0-9]+\.[0-9]+)[0-9A-Za-z.+-]*$ ]] || die 'Invalid version.'
version=${BASH_REMATCH[1]}
serial=${GITHUB_RUN_NUMBER:-1}.${GITHUB_RUN_ATTEMPT:-1}
[[ $serial =~ ^[0-9]+[.][0-9]+$ ]] || die 'Invalid build number.'
[[ -f "$payload/launch.py" && -x "$payload/python/bin/python3" ]] || die 'Missing desktop payload.'
arch=$(uname -m)
case "$arch" in
    arm64|x86_64) ;;
    *) die "Unsupported CPU $arch" ;;
esac
lipo "$payload/python/bin/python3" -verify_arch "$arch"

identity=${CHEMREFINE_MAC_SIGN_IDENTITY:--}
profile=${CHEMREFINE_MAC_NOTARY_PROFILE:-}
if [[ $identity == - ]]; then
    [[ -z $profile ]] || die 'Apple notarization requires a Developer ID Application identity.'
    signing=(--sign - --timestamp=none)
    echo 'Using ad-hoc signatures for local testing. This build is not notarized.'
else
    signing=(--sign "$identity" --options runtime --timestamp)
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/chemrefine.XXXXXXXX")
mount="$work/mounted"
mounted=0
cleanup() {
    if [[ $mounted == 1 ]]; then
        hdiutil detach "$mount" || return 1
    fi
    # Both copies contain a read-only Python tree. Do not follow any symlink.
    chmod -R -P u+w "$work"
    rm -rf "$work"
}
trap cleanup EXIT
stage="$work/disk"
app="$stage/$name.app"
resources="$app/Contents/Resources"
binary="$app/Contents/MacOS/ChemRefine"
mkdir -p "$app/Contents/MacOS" "$work/ChemRefine.iconset"
ditto --norsrc "$payload" "$resources"
ln -s /Applications "$stage/Applications"

# Reuse the product artwork at each Finder size, including Retina displays.
icon="$here/../../../src/chemrefine/gui/static/brand/icon-512.png"
for size in 16 32 128 256 512; do
    dest="$work/ChemRefine.iconset/icon_${size}x${size}"
    sips -z "$size" "$size" "$icon" --out "$dest.png" >/dev/null
    sips -z "$((size * 2))" "$((size * 2))" "$icon" --out "$dest@2x.png" >/dev/null
done
iconutil -c icns -o "$resources/ChemRefine.icns" "$work/ChemRefine.iconset"

cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
    <key>CFBundleIdentifier</key><string>$identifier</string>
    <key>CFBundleName</key><string>$name</string>
    <key>CFBundleDisplayName</key><string>$name</string>
    <key>CFBundleExecutable</key><string>ChemRefine</string>
    <key>CFBundleIconFile</key><string>ChemRefine.icns</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>CFBundleVersion</key><string>$serial</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>LSMinimumSystemVersion</key><string>14.0</string>
</dict></plist>
PLIST
plutil -lint "$app/Contents/Info.plist"
xcrun clang -arch "$arch" -mmacosx-version-min=14.0 -Wall -Wextra -Werror -Os \
    "$here/launcher.c" -o "$binary"

# Wheel libraries can have arbitrary filenames. Sign all Mach-O files before
# sealing the outer app. Exit the interpreter before signing its own binary.
"$resources/python/bin/python3" -I -B - "$resources" > "$work/macho" <<'PY'
import os
from pathlib import Path
import sys

magics = {0xfeedface, 0xfeedfacf, 0xcafebabe, 0xcafebabf}
headers = {n.to_bytes(4, order) for n in magics for order in ("big", "little")}
root = Path(sys.argv[1])
for item in sorted(root.rglob("*")):
    if item.is_symlink():
        if item.readlink().is_absolute() or not item.resolve().is_relative_to(root.resolve()):
            raise SystemExit(f"Cannot relocate {item}")
    elif item.is_file():
        with item.open("rb") as stream:
            if stream.read(4) in headers:
                sys.stdout.buffer.write(os.fsencode(item) + b"\0")
PY
[[ -s "$work/macho" ]] || die 'Expected a native macOS interpreter.'
while IFS= read -r -d '' library; do
    codesign --force "${signing[@]}" "$library"
    codesign --verify --strict "$library"
done < "$work/macho"
chmod -R -P a-w "$resources/python"
codesign --force "${signing[@]}" "$app"
codesign --verify --deep --strict "$app"

image="$work/$stem.dmg"
hdiutil create -quiet -volname "$name" -fs HFS+ -format UDZO -srcfolder "$stage" "$image"
if [[ $identity != - ]]; then
    codesign --force --sign "$identity" --timestamp "$image"
    codesign --verify --strict "$image"
fi
if [[ -n $profile ]]; then
    xcrun notarytool submit "$image" --keychain-profile "$profile" --wait
    xcrun stapler staple "$image"
    xcrun stapler validate "$image"
fi

# Reproduce dragging the app into a new location. Exercise the copy only
# after ejecting the image and check that launch left the seal intact.
installed="$work/Applications Études/$name.app"
mkdir -p "$mount" "$work/home" "$work/temp" "$(dirname "$installed")"
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$mount" "$image"
mounted=1
[[ $(readlink "$mount/Applications") == /Applications ]] || die 'Missing Applications link.'
ditto "$mount/$name.app" "$installed"
hdiutil detach "$mount"
mounted=0
(
    cd "$work/home"
    env -i HOME="$work/home" TMPDIR="$work/temp" PATH=/usr/bin:/bin LANG=en_US.UTF-8 \
        "$installed/Contents/MacOS/ChemRefine" --self-test
    # Exercise the copy from the disk image. Use a separate home and clean environment
    # for CPU-only reference checks, without carrying credentials into engine setup.
    if [[ -n ${CHEMREFINE_MAC_VALIDATION:-} ]]; then
        env -i HOME="$work/home" TMPDIR="$work/temp" PATH=/usr/bin:/bin LANG=en_US.UTF-8 \
            OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            "$installed/Contents/Resources/python/bin/python3" -I -B -X utf8 \
            "$here/../qualify.py" --engine pyscf --engine qiskit \
            --output "$CHEMREFINE_MAC_VALIDATION"
    fi
)
codesign --verify --deep --strict "$installed"
if [[ ${QUAC_STERLING_SOURCE:-} == 1 ]]; then
    # Exercise the actual updater against a disposable installation, after the
    # image has passed the native launch checks. Neither copy is executed here.
    env -i HOME="$work/home" TMPDIR="$work/temp" PATH=/usr/bin:/bin LANG=en_US.UTF-8 \
        "$installed/Contents/Resources/python/bin/python3" -I -B -X utf8 \
        "$here/check_update.py" "$installed" "$image"
fi
mv "$image" "$out/$stem.dmg"
