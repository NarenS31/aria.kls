#!/usr/bin/env bash
# Renders public/icons/{16,48,128}.png from icon-src/*.svg (the ARIA symbol: ink A, yellow crossbar). Needs rsvg-convert (brew install librsvg).
# The 16 px icon uses a heavier variant so the crossbar stays visible.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v rsvg-convert >/dev/null || { echo "rsvg-convert not found (brew install librsvg)" >&2; exit 1; }
mkdir -p public/icons
rsvg-convert -w 128 -h 128 icon-src/icon.svg -o public/icons/128.png
rsvg-convert -w 48 -h 48 icon-src/icon.svg -o public/icons/48.png
rsvg-convert -w 16 -h 16 icon-src/icon-small.svg -o public/icons/16.png
echo "icons written"
