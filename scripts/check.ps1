param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('lint', 'complexity', 'typecheck', 'test')]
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
        'complexity' { poetry run ruff check --select C901 --config 'lint.mccabe.max-complexity = 20' @Targets }
        'typecheck' { poetry run mypy @Targets }
        'test'      { poetry run pytest @Targets }
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
