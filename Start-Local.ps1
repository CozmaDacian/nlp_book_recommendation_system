$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    docker compose up -d --build --wait db
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
