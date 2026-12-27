[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $BackupPath,
    [ValidatePattern('^[a-z][a-z0-9_]{0,62}$')]
    [string] $Database = 'catalog_restored'
)

$ErrorActionPreference = 'Stop'
$archive = (Resolve-Path -LiteralPath $BackupPath).Path
if (Test-Path -LiteralPath "$archive.sha256") {
    $expected = (Get-Content -LiteralPath "$archive.sha256" -Raw).Trim()
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ine $expected) {
        throw 'Backup checksum does not match'
    }
}
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $container = docker compose ps -q db
    if ($LASTEXITCODE -ne 0 -or -not $container) { throw 'Start the catalog container first.' }
    $remote = "/tmp/book-catalog-$([Guid]::NewGuid().ToString('N')).dump"
    try {
        docker container cp $archive "${container}:$remote"
        if ($LASTEXITCODE -ne 0) { throw 'Could not copy the archive into Docker' }
        docker compose exec -T db pg_restore -l $remote | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL could not read the backup archive' }
        docker compose exec -T db createdb -U catalog --template=template0 -- $Database
        if ($LASTEXITCODE -ne 0) { throw 'Could not create a fresh database. Choose an unused database name.' }
        # Older pg_dump versions can emit the internal pg_attver column option.
        # Filter its standalone schema statements without touching COPY data.
        $restore = @'
set -e -o pipefail
export PGUSER=catalog
restore_sql() {
    printf 'BEGIN;\n' &&
    pg_restore --no-owner --no-acl --section=pre-data -f - "$1" |
        sed -E '/^ALTER TABLE ONLY .* ALTER COLUMN .* SET \(pg_attver=[0-9]+\);$/d' &&
    pg_restore --no-owner --no-acl --section=data --section=post-data -f - "$1" &&
    printf 'COMMIT;\n'
}
restore_sql "$1" | psql -X -q -v ON_ERROR_STOP=1 -d "$2"
'@
        docker compose exec -T db bash -c $restore restore-catalog $remote $Database
        if ($LASTEXITCODE -ne 0) { throw "Restore failed. Database $Database was newly created and was left for inspection." }
        docker compose exec -T db psql -U catalog -d $Database -v ON_ERROR_STOP=1 -Atc 'select version_num from alembic_version'
        if ($LASTEXITCODE -ne 0) { throw 'Could not verify the restored schema revision' }
        Write-Output "Restored $Database. Set CATALOG_DATABASE to that name to make it the active catalog."
    } finally {
        docker compose exec -T db rm -f -- $remote
    }
} finally {
    Pop-Location
}
