#!/bin/bash

set -e

echo "==================================="
echo "Build Validation Script"
echo "==================================="
echo ""

DIST_DIR="./dist"
FAILED=0

check_file() {
    local file=$1
    local description=$2

    if [ ! -f "$file" ]; then
        echo "❌ FAIL: $description not found at $file"
        FAILED=1
        return 1
    fi

    if [ ! -s "$file" ]; then
        echo "❌ FAIL: $description is empty at $file"
        FAILED=1
        return 1
    fi

    echo "✅ PASS: $description exists and has content"
    return 0
}

check_string_in_file() {
    local file=$1
    local search_string=$2
    local description=$3

    if ! grep -q "$search_string" "$file" 2>/dev/null; then
        echo "❌ FAIL: $description - '$search_string' not found in $file"
        FAILED=1
        return 1
    fi

    echo "✅ PASS: $description"
    return 0
}

check_pattern_not_in_file() {
    local file=$1
    local pattern=$2
    local description=$3

    if grep -qE "$pattern" "$file" 2>/dev/null; then
        echo "❌ FAIL: $description - found in $file:"
        grep -oE "$pattern" "$file" | head -3
        FAILED=1
        return 1
    fi

    echo "✅ PASS: $description"
    return 0
}

# An import, export-from or require of a package (any specifier that isn't a
# relative path). Matches statements, not plain text, so CDN URLs don't count.
PACKAGE_IMPORT="(from|import|require)[[:space:]]*\(?[[:space:]]*['\"][^./'\"]"

echo "Checking build outputs..."
echo ""

echo "📦 ESM Build:"
check_file "$DIST_DIR/index.esm.js" "ESM bundle"
check_file "$DIST_DIR/index.esm.js.map" "ESM source map"
check_file "$DIST_DIR/index.esm.min.js" "ESM minified bundle"
check_file "$DIST_DIR/index.esm.min.js.map" "ESM minified source map"
echo ""

echo "📦 CommonJS Build:"
check_file "$DIST_DIR/index.cjs" "CJS bundle"
check_file "$DIST_DIR/index.cjs.map" "CJS source map"
echo ""

echo "📦 UMD Build:"
check_file "$DIST_DIR/index.umd.js" "UMD bundle"
check_file "$DIST_DIR/index.umd.js.map" "UMD source map"
echo ""

echo "📦 Worker Bundle:"
check_file "$DIST_DIR/webeyetrack.worker.js" "Worker bundle"
check_file "$DIST_DIR/webeyetrack.worker.js.map" "Worker source map"
echo ""

echo "📦 TypeScript Declarations:"
check_file "$DIST_DIR/index.d.ts" "Type declarations"
echo ""

echo "🔍 Validating exports..."
echo ""

echo "ESM Exports:"
check_string_in_file "$DIST_DIR/index.esm.js" "WebEyeTrackProxy" "WebEyeTrackProxy class exported"
check_string_in_file "$DIST_DIR/index.esm.js" "WebcamClient" "WebcamClient class exported"
echo ""

echo "Package has no runtime dependencies:"
for file in index.esm.js index.esm.min.js index.cjs index.d.ts; do
    check_pattern_not_in_file "$DIST_DIR/$file" "$PACKAGE_IMPORT" "$file imports no packages"
done
check_pattern_not_in_file "$DIST_DIR/index.cjs" "require\(['\"]" "index.cjs is self-contained (no require calls)"
if node -e '
const pkg = require("./package.json");
const runtime = { ...pkg.dependencies, ...pkg.peerDependencies, ...pkg.optionalDependencies };
if (Object.keys(runtime).length) { console.log(Object.keys(runtime).join(", ")); process.exit(1); }
'; then
    echo "✅ PASS: package.json declares no runtime dependencies"
else
    echo "❌ FAIL: package.json declares the runtime dependencies above"
    FAILED=1
    exit 1
fi
echo ""

echo "📦 Published files:"
if npm pack --dry-run --json 2>/dev/null | node -e '
let json = "";
process.stdin.on("data", (chunk) => (json += chunk)).on("end", () => {
  const files = JSON.parse(json)[0].files.map((file) => file.path);
  const required = ["dist/index.esm.js", "dist/index.cjs", "dist/index.d.ts", "dist/index.umd.js", "dist/webeyetrack.worker.js", "dist/webeyetrack.worker.js.LICENSE.txt", "README.md", "LICENSE"];
  const missing = required.filter((path) => !files.includes(path));
  const intermediate = files.filter((path) => path.startsWith("dist/types/"));
  if (missing.length || intermediate.length) {
    console.log("missing:", missing.join(", ") || "none", "| dist/types files:", intermediate.length);
    process.exit(1);
  }
});
'; then
    echo "✅ PASS: package contains the bundles and the worker license notice, and no dist/types declarations"
else
    echo "❌ FAIL: published file list is wrong"
    FAILED=1
    exit 1
fi
echo ""

echo "CJS Exports:"
check_string_in_file "$DIST_DIR/index.cjs" "exports" "CommonJS exports present"
echo ""

echo "UMD Exports:"
check_string_in_file "$DIST_DIR/index.umd.js" "WebEyeTrack" "UMD WebEyeTrack global"
echo ""

echo "TypeScript Declarations:"
check_string_in_file "$DIST_DIR/index.d.ts" "WebEyeTrackProxy" "WebEyeTrackProxy types exported"
check_string_in_file "$DIST_DIR/index.d.ts" "GazeResult" "GazeResult types exported"
check_string_in_file "$DIST_DIR/index.d.ts" "MemoryReport" "MemoryReport types exported"
check_string_in_file "$DIST_DIR/index.d.ts" "IDisposable" "IDisposable types exported"
check_string_in_file "$DIST_DIR/index.d.ts" "WorkerConfig" "WorkerConfig types exported"
echo ""

echo "Worker Bundle Validation:"
check_string_in_file "$DIST_DIR/webeyetrack.worker.js" "WebEyeTrack" "Worker contains WebEyeTrack"
check_string_in_file "$DIST_DIR/webeyetrack.worker.js" "importScripts" "Worker loads MediaPipe from CDN"
if node scripts/write-worker-notice.js --check; then
    echo "✅ PASS: Worker notice holds the full license text of WebEyeTrack and every bundled package"
else
    echo "❌ FAIL: Worker notice is incomplete"
    FAILED=1
    exit 1
fi
echo ""

echo "==================================="
if [ $FAILED -eq 0 ]; then
    echo "✅ All validation checks passed!"
    echo "==================================="
    exit 0
else
    echo "❌ Some validation checks failed"
    echo "==================================="
    exit 1
fi
