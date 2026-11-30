param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('lint', 'typecheck', 'test')]
    [string]$Check,
    [Parameter(ValueFromRemainingArguments)]
    [string[]]$Targets
)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (!$Targets) {
        $Targets = if ($Check -eq 'test') { 'tests' } else { 'src', 'tests' }
    }
    switch ($Check) {
        'lint'      { poetry run ruff check @Targets }
        'typecheck' { poetry run mypy @Targets }
        'test'      { poetry run pytest @Targets }
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
