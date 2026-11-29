$ErrorActionPreference = "Stop"

$Repo = "samehaisaa/xpeek"
$InstallDir = if ($env:XPEEK_INSTALL_DIR) { $env:XPEEK_INSTALL_DIR } else { Join-Path $HOME ".local\bin" }
$Target = "x86_64-pc-windows-msvc"
$Version = if ($env:XPEEK_VERSION) { $env:XPEEK_VERSION } else { "latest" }

$Url = if ($Version -eq "latest") {
    "https://github.com/$Repo/releases/latest/download/xpeek-$Target.zip"
} else {
    "https://github.com/$Repo/releases/download/$Version/xpeek-$Target.zip"
}

$Tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("xpeek-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $Tmp | Out-Null

try {
    $ZipPath = Join-Path $Tmp "xpeek.zip"
    Write-Host "Downloading $Url..."
    curl.exe -fsSL $Url -o $ZipPath
    Expand-Archive -Path $ZipPath -DestinationPath $Tmp -Force
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item (Join-Path $Tmp "xpeek.exe") (Join-Path $InstallDir "xpeek.exe") -Force
    Write-Host "Installed xpeek to $(Join-Path $InstallDir 'xpeek.exe')"
} finally {
    Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}
