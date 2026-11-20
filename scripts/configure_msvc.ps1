$ErrorActionPreference = 'Stop'

# GitHub-hosted Windows runners include vswhere even when the MSVC compiler is
# not on PATH. The no-CRT fixtures need only the x64 compiler and linker tools.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$binDirectory = $null
if (Test-Path -LiteralPath $vswhere) {
    $installation = & $vswhere -latest -products '*' `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath | Select-Object -First 1
    if ($installation) {
        $toolsRoot = Join-Path $installation 'VC\Tools\MSVC'
        if (Test-Path -LiteralPath $toolsRoot) {
            $versions = Get-ChildItem -LiteralPath $toolsRoot -Directory |
                Where-Object { $_.Name -match '^\d+(\.\d+)+$' } |
                Sort-Object { [version]$_.Name } -Descending
            foreach ($version in $versions) {
                $candidate = Join-Path $version.FullName 'bin\Hostx64\x64'
                if ((Test-Path -LiteralPath (Join-Path $candidate 'cl.exe')) -and
                    (Test-Path -LiteralPath (Join-Path $candidate 'link.exe')) -and
                    (Test-Path -LiteralPath (Join-Path $candidate 'lib.exe'))) {
                    $binDirectory = $candidate
                    break
                }
            }
        }
    }
}

if ($binDirectory) {
    Add-Content -LiteralPath $env:GITHUB_PATH -Value $binDirectory -Encoding utf8
    Add-Content -LiteralPath $env:GITHUB_OUTPUT -Value 'available=true' -Encoding utf8
    Write-Host "Using MSVC x64 tools: $binDirectory"
} else {
    Add-Content -LiteralPath $env:GITHUB_OUTPUT -Value 'available=false' -Encoding utf8
    Write-Warning 'MSVC x64 tools were not found; compiler-based tests will be skipped.'
}
