$ErrorActionPreference = "Stop"

$version = "1.13.8"
$androidRoot = $PSScriptRoot
$dependencyRoot = Join-Path $androidRoot ".deps"
$archive = Join-Path $dependencyRoot "sherpa-onnx-$version.aar"
$downloadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v$version/sherpa-onnx-$version.aar"
$headerDirectory = Join-Path $dependencyRoot "include/sherpa-onnx"
$header = Join-Path $headerDirectory "c-api.h"
$headerUrl = "https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v$version/sherpa-onnx/c-api/c-api.h"
$modelDirectory = Join-Path (Split-Path $androidRoot -Parent | Split-Path -Parent) "models/vad"
$model = Join-Path $modelDirectory "silero_vad.onnx"
$modelUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"

New-Item -ItemType Directory -Force -Path $dependencyRoot | Out-Null
if (-not (Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -Uri $downloadUrl -OutFile $archive
}
New-Item -ItemType Directory -Force -Path $headerDirectory | Out-Null
if (-not (Test-Path -LiteralPath $header)) {
    Invoke-WebRequest -Uri $headerUrl -OutFile $header
}
New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null
if (-not (Test-Path -LiteralPath $model)) {
    Invoke-WebRequest -Uri $modelUrl -OutFile $model
}

Push-Location $dependencyRoot
try {
    tar -xf $archive `
        "jni/arm64-v8a/libonnxruntime.so" `
        "jni/arm64-v8a/libsherpa-onnx-c-api.so" `
        "jni/x86_64/libonnxruntime.so" `
        "jni/x86_64/libsherpa-onnx-c-api.so"
} finally {
    Pop-Location
}

Write-Host "sherpa-onnx $version Android runtime is ready in $dependencyRoot"
