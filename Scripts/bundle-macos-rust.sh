#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/homebrew/bin:${HOME}/.cargo/bin:${PATH}"

UNIVERSAL=0
DMG_OUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --universal)
      UNIVERSAL=1
      shift
      ;;
    --dmg)
      DMG_OUT="${2:?Missing path after --dmg}"
      shift 2
      ;;
    *)
      echo "Usage: $0 [--universal] [--dmg <output.dmg>]" >&2
      exit 1
      ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="${ROOT_DIR}/build/MyeKraken.app"
STAGE_DIR="${ROOT_DIR}/build/.MyeKraken.staging"
CONTENTS="${STAGE_DIR}/Contents"
MACOS_DIR="${CONTENTS}/MacOS"
RES_DIR="${CONTENTS}/Resources"

cd "${ROOT_DIR}"

# Read workspace version from Cargo.toml (fallback to 0.2.0 if unavailable)
VERSION="$(awk -F'"' '/^version[[:space:]]*=/ {print $2; exit}' "${ROOT_DIR}/Cargo.toml")"
VERSION="${VERSION:-0.2.0}"

rm -rf "${STAGE_DIR}"
mkdir -p "${MACOS_DIR}" "${RES_DIR}"

if [[ "${UNIVERSAL}" -eq 1 ]]; then
  echo "Building myekraken (release, locked, macOS universal arm64 + x86_64)..."
  cargo build --release --locked --target aarch64-apple-darwin -p myekraken-app
  cargo build --release --locked --target x86_64-apple-darwin -p myekraken-app
  lipo -create \
    "${ROOT_DIR}/target/aarch64-apple-darwin/release/myekraken" \
    "${ROOT_DIR}/target/x86_64-apple-darwin/release/myekraken" \
    -output "${MACOS_DIR}/MyeKraken"
  chmod +x "${MACOS_DIR}/MyeKraken"
  lipo -info "${MACOS_DIR}/MyeKraken"
else
  echo "Building myekraken (release, locked)..."
  cargo build --release --locked -p myekraken-app
  cp "${ROOT_DIR}/target/release/myekraken" "${MACOS_DIR}/MyeKraken"
fi

echo "Assembling ${APP_DIR} (v${VERSION})..."

# Render Info.plist with concrete bundle values (matching Config/Info.plist keys)
sed \
  -e 's/\$(DEVELOPMENT_LANGUAGE)/en/g' \
  -e 's/\$(EXECUTABLE_NAME)/MyeKraken/g' \
  -e 's/\$(PRODUCT_BUNDLE_IDENTIFIER)/com.myekraken.MyeKraken/g' \
  "${ROOT_DIR}/Config/Info.plist" > "${CONTENTS}/Info.plist"

# Inject AppIcon keys and compile Assets.xcassets into AppIcon.icns + Assets.car before moving into .app
if command -v xcrun >/dev/null 2>&1 && [ -d "${ROOT_DIR}/packaging/macos/Assets.xcassets" ]; then
  PARTIAL_PLIST="${ROOT_DIR}/build/assetcatalog_partial.plist"
  xcrun actool \
    --compile "${RES_DIR}" \
    --platform macosx \
    --minimum-deployment-target 15.0 \
    --app-icon AppIcon \
    --output-partial-info-plist "${PARTIAL_PLIST}" \
    "${ROOT_DIR}/packaging/macos/Assets.xcassets" >/dev/null
  /usr/libexec/PlistBuddy -c "Merge ${PARTIAL_PLIST}" "${CONTENTS}/Info.plist" >/dev/null 2>&1 || true
  rm -f "${PARTIAL_PLIST}"
fi

/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString ${VERSION}" "${CONTENTS}/Info.plist" >/dev/null 2>&1 || true
/usr/libexec/PlistBuddy -c "Add :LSMinimumSystemVersion string 15.0" "${CONTENTS}/Info.plist" >/dev/null 2>&1 || true
/usr/libexec/PlistBuddy -c "Add :NSHighResolutionCapable bool true" "${CONTENTS}/Info.plist" >/dev/null 2>&1 || true

# Move completed bundle into place only after Info.plist and AppIcon resources are finalized
rm -rf "${APP_DIR}"
mv "${STAGE_DIR}" "${APP_DIR}"

# Sign with Apple Developer ID when CODESIGN_IDENTITY is configured (release CI),
# otherwise ad-hoc sign with a stable designated requirement so local macOS TCC grants persist.
SIGN_ID="${CODESIGN_IDENTITY:--}"
if [[ "${SIGN_ID}" == "-" ]]; then
  codesign \
    --force \
    --sign - \
    -r='designated => identifier "com.myekraken.MyeKraken"' \
    --entitlements "${ROOT_DIR}/Config/MyeKraken.entitlements" \
    --timestamp=none \
    "${APP_DIR}"
else
  codesign \
    --force \
    --sign "${SIGN_ID}" \
    --options runtime \
    --entitlements "${ROOT_DIR}/Config/MyeKraken.entitlements" \
    --timestamp \
    "${APP_DIR}"
fi

# Refresh LaunchServices metadata so Finder and Dock immediately display AppIcon
touch "${APP_DIR}"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [ -x "${LSREGISTER}" ]; then
  "${LSREGISTER}" -f "${APP_DIR}" >/dev/null 2>&1 || true
fi

echo "Built and signed: ${APP_DIR}"

if [[ -n "${DMG_OUT}" ]]; then
  DMG_STAGE="${ROOT_DIR}/build/.dmg.staging"
  rm -rf "${DMG_STAGE}" "${DMG_OUT}"
  mkdir -p "${DMG_STAGE}" "$(dirname "${DMG_OUT}")"
  cp -R "${APP_DIR}" "${DMG_STAGE}/MyeKraken.app"
  ln -s /Applications "${DMG_STAGE}/Applications"
  hdiutil create \
    -volname "MyeKraken ${VERSION}" \
    -srcfolder "${DMG_STAGE}" \
    -ov \
    -format UDZO \
    "${DMG_OUT}" >/dev/null
  rm -rf "${DMG_STAGE}"
  echo "Packaged DMG: ${DMG_OUT}"
fi
