#!/bin/bash
# Signs dist/Splicewell.app for this computer only (no Apple account) and puts it in a disk image.
#   packaging/macos/make_dmg.sh 0.1.0
set -euo pipefail
cd "$(dirname "$0")/../.."
VERSION="$1"
APP=dist/Splicewell.app
OUT="dist/Splicewell-$VERSION-macos-$(uname -m).dmg"

codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
ditto "$APP" "$STAGE/Splicewell.app"
ln -s /Applications "$STAGE/Applications"
cp packaging/OPENING.txt "$STAGE/Read me first.txt"
rm -f "$OUT"
for try in 1 2 3; do  # hdiutil sometimes says "Resource busy" and works a moment later
  hdiutil create -volname Splicewell -srcfolder "$STAGE" -fs HFS+ -format UDZO -ov "$OUT" && break
  [ "$try" = 3 ] && exit 1
  sleep 5
done
echo "$OUT"
