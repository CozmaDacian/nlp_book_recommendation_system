[CmdletBinding()]
param(
    [string] $OutputPath,
    [ValidatePattern('^[a-z][a-z0-9_]{0,62}$')]
    [string] $Database
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $container = docker compose ps -q db
    if ($LASTEXITCODE -ne 0 -or -not $container) { throw 'Start the catalog container first.' }
    if (-not $Database) {
        $Database = docker compose exec -T db printenv POSTGRES_DB
        if ($LASTEXITCODE -ne 0 -or $Database -cnotmatch '^[a-z][a-z0-9_]{0,62}$') {
            throw 'Could not determine the active catalog database. Pass -Database explicitly.'
        }
    }
    if (-not $OutputPath) {
        $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
        $OutputPath = Join-Path (Get-Location).Path "data\backups\$Database-$stamp.dump"
    }
    $destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputPath)
    if (Test-Path -LiteralPath $destination) { throw "Backup already exists at $destination" }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destination) | Out-Null
    $token = [Guid]::NewGuid().ToString('N')
    $remote = "/tmp/book-catalog-$token.dump"
    $partial = "$destination.$token.partial"
    try {
        docker compose exec -T db pg_dump -U catalog -Fc -f $remote $Database
        if ($LASTEXITCODE -ne 0) { throw 'pg_dump failed' }
        docker compose exec -T db pg_restore -l $remote | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL could not read the backup archive' }
        docker container cp "${container}:$remote" $partial
        if ($LASTEXITCODE -ne 0) { throw 'Could not copy the backup out of Docker' }
        Move-Item -LiteralPath $partial -Destination $destination
        $hash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
        Set-Content -LiteralPath "$destination.sha256" -Value $hash -Encoding ascii
        Get-Item -LiteralPath $destination | Select-Object FullName,Length
    } finally {
        docker compose exec -T db rm -f -- $remote
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial }
    }
} finally {
    Pop-Location
}
