param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('lint', 'complexity', 'typecheck', 'test', 'web-typecheck', 'web-build', 'web-test')]
    [string]$Check,
    [Parameter(ValueFromRemainingArguments)]
    [string[]]$Targets
)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if ($Check.StartsWith('web-')) {
        npm --prefix web run $Check.Substring(4) -- @Targets
        exit $LASTEXITCODE
    }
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
