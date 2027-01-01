# Starts Splicewell from its source on Windows. The first run sets it up, which takes a few minutes.
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1 "My film.splicewell"
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1 --self-test
$here = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $here ".venv"
$python = Join-Path $venv "Scripts\python.exe"

if (-not (Test-Path $python)) {
    $found = $null
    foreach ($try in @(@("py", "-3.13"), @("py", "-3.12"), @("py", "-3"), @("python"))) {
        $cmd = $try[0]
        $extra = @($try | Select-Object -Skip 1)
        if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { continue }
        & $cmd @extra -c "import sys; sys.exit(sys.version_info < (3, 12))" 2>$null
        if ($LASTEXITCODE -eq 0) { $found = $try; break }
    }
    if (-not $found) {
        Write-Host "Splicewell needs Python 3.12 or newer. Get it from https://www.python.org/downloads/ and run this again."
        exit 1
    }
    Write-Host "Setting up. This happens once."
    $cmd = $found[0]
    $extra = @($found | Select-Object -Skip 1)
    & $cmd @extra -m venv $venv
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

# Install again when the list of packages has changed since last time.
$list = Join-Path $here "pyproject.toml"
$done = Join-Path $venv "installed.toml"
if (-not (Test-Path $done) -or (Get-FileHash $list).Hash -ne (Get-FileHash $done).Hash) {
    & $python -m pip install --quiet --upgrade pip
    & $python -m pip install --quiet -e $here
    if ($LASTEXITCODE -ne 0) { exit 1 }
    Copy-Item $list $done
}
& $python -m splicewell @args
exit $LASTEXITCODE
