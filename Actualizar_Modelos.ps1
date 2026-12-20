$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $models = & ollama list
    if ($LASTEXITCODE -ne 0) { throw 'Abre Ollama antes de continuar.' }
    if (-not ($models -match 'qwen3\.5:9b')) {
        throw 'Falta qwen3.5:9b. Descárgalo con ollama pull qwen3.5:9b y repite.'
    }
    foreach ($letter in @('a','b','c','d','e')) {
        & ollama create "raspberrypi-$letter" -f ".\Modelfile-$($letter.ToUpper())"
        if ($LASTEXITCODE -ne 0) { throw "No se pudo actualizar raspberrypi-$letter" }
    }
    & ollama create asistente-raspberrypi -f .\Modelfile
    if ($LASTEXITCODE -ne 0) { throw 'No se pudo actualizar el tutor final.' }
    & ollama list
} finally { Pop-Location }
