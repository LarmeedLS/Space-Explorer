<#
.SYNOPSIS
    Space-Explorer Portable Windows Auto-Updater

.DESCRIPTION
    Downloads the latest Space-Explorer Windows (.7z) release from GitHub,
    verifies SHA256.txt when published, extracts to a same-volume staging
    directory, and atomically swaps files in-place with automatic rollback.

.EXAMPLE
    .\update.ps1
    .\update.ps1 -Check
    .\update.ps1 -Force
#>
[CmdletBinding()]
param(
    [switch]$Check,
    [switch]$Force,
    [switch]$SkipVerify,
    [int]$WaitPid = 0,
    [switch]$Relaunch,
    [switch]$PauseOnError,
    [switch]$Yes,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$GitHubRepo = 'LarmeedLS/Space-Explorer'
$ApiUrl = "https://api.github.com/repos/$GitHubRepo/releases/latest"

function Write-Info    { param([string]$Msg) Write-Host "[INFO] $Msg" -ForegroundColor Cyan }
function Write-Ok      { param([string]$Msg) Write-Host "[OK]   $Msg" -ForegroundColor Green }
function Write-Warn    { param([string]$Msg) Write-Host "[WARN] $Msg" -ForegroundColor Yellow }
function Write-Err     { param([string]$Msg) Write-Host "[ERROR] $Msg" -ForegroundColor Red }

if ($Help) {
    Write-Host "Space-Explorer Windows Auto-Updater" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Usage: update.bat [OPTIONS]   (or powershell -File update.ps1 [OPTIONS])"
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  -Check          Check if a newer release is available without modifying files"
    Write-Host "  -Force          Download and reinstall even if already on the latest version"
    Write-Host "  -SkipVerify     Skip SHA256.txt verification (not recommended)"
    Write-Host "  -WaitPid <PID>  Wait for running game PID to exit before updating"
    Write-Host "  -Relaunch       Relaunch Space-Explorer after a successful update"
    Write-Host "  -PauseOnError   Wait for Enter before closing if an error occurs"
    Write-Host "  -Yes            Run non-interactively (accepted for game handoff)"
    Write-Host "  -Help           Show this help message"
    exit 0
}

# Ensure TLS 1.2 for GitHub HTTPS on Windows PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$InstallDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Guard against accidentally running inside the Git source repository
$ParentDir = Split-Path -Parent $InstallDir
if ((Test-Path (Join-Path $InstallDir 'Cargo.toml')) -and (Test-Path (Join-Path $InstallDir 'src\main.rs'))) {
    Write-Err "This updater is meant for portable release folders, not the Git source repository."
    Write-Info "To update a source checkout, run 'git pull' and rebuild with cargo."
    exit 1
}
if (((Split-Path -Leaf $InstallDir) -eq 'tools') -and
    (Test-Path (Join-Path $ParentDir 'Cargo.toml')) -and
    (Test-Path (Join-Path $ParentDir 'src\main.rs'))) {
    Write-Err "This updater is meant for portable release folders, not 'tools\' inside the Git source repository."
    exit 1
}

function Normalize-Version {
    param([string]$Ver)
    if ([string]::IsNullOrWhiteSpace($Ver)) { return 'unknown' }
    return ($Ver.Trim() -replace '^[vV]', '')
}

function Get-InstalledVersion {
    $verFile = Join-Path $InstallDir 'VERSION.txt'
    if (Test-Path $verFile) {
        $firstLine = Get-Content -Path $verFile -TotalCount 1 -ErrorAction SilentlyContinue
        return Normalize-Version $firstLine
    }
    return 'unknown'
}

function Find-7zExtractor {
    # 1. Bundled or PATH 7-Zip executables
    foreach ($candidate in @(
        (Join-Path $InstallDir '7z.exe'),
        (Join-Path $InstallDir '7za.exe'),
        (Join-Path $InstallDir '7zr.exe')
    )) {
        if (Test-Path $candidate) {
            return @{ Path = $candidate; Kind = '7z' }
        }
    }

    foreach ($cmdName in @('7z.exe', '7zz.exe', '7za.exe', '7zr.exe')) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd) {
            return @{ Path = $cmd.Source; Kind = '7z' }
        }
    }

    # 2. Standard 7-Zip installation paths
    foreach ($stdPath in @(
        'C:\Program Files\7-Zip\7z.exe',
        'C:\Program Files (x86)\7-Zip\7z.exe'
    )) {
        if (Test-Path $stdPath) {
            return @{ Path = $stdPath; Kind = '7z' }
        }
    }

    # 3. Built-in Windows 11 23H2+ tar.exe (bsdtar / libarchive >= 3.7 supports .7z natively)
    $tarPath = Join-Path $env:SystemRoot 'System32\tar.exe'
    if (-not (Test-Path $tarPath)) {
        $tarCmd = Get-Command 'tar.exe' -ErrorAction SilentlyContinue
        if ($tarCmd) { $tarPath = $tarCmd.Source } else { $tarPath = $null }
    }

    if ($tarPath) {
        try {
            $verOutput = (& $tarPath --version 2>&1) -join ' '
            if ($verOutput -match 'libarchive\s+(\d+)\.(\d+)') {
                $major = [int]$Matches[1]
                $minor = [int]$Matches[2]
                if (($major -gt 3) -or ($major -eq 3 -and $minor -ge 7)) {
                    return @{ Path = $tarPath; Kind = 'bsdtar' }
                }
            }
        } catch {
            # Ignore tar version probe error and fall through to install guidance
        }
    }

    return $null
}

function Download-File {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    $curlExe = Get-Command 'curl.exe' -ErrorAction SilentlyContinue
    if ($curlExe) {
        & $curlExe.Source -fL --progress-bar -H "User-Agent: Space-Explorer-Updater" -o $Destination $Url
        if ($LASTEXITCODE -ne 0) {
            throw "curl.exe failed with exit code $LASTEXITCODE while downloading $Url"
        }
    } else {
        $headers = @{ 'User-Agent' = 'Space-Explorer-Updater' }
        Invoke-WebRequest -Uri $Url -OutFile $Destination -Headers $headers -UseBasicParsing
    }
}

Write-Host "Space-Explorer Auto-Updater (Windows)" -ForegroundColor Cyan
Write-Host ""

$InstalledVer = Get-InstalledVersion
Write-Info "Install directory: $InstallDir"
Write-Info "Installed version: $InstalledVer"

$Extractor = $null
if (-not $Check) {
    $Extractor = Find-7zExtractor
    if ($null -eq $Extractor) {
        Write-Err "No .7z extractor found (7-Zip or Windows 11 23H2+ tar.exe with libarchive >= 3.7 is required)."
        Write-Host ""
        Write-Host "Install 7-Zip via winget or the official website, then re-run update.bat:"
        Write-Host "  winget install 7zip.7zip"
        Write-Host "  https://www.7-zip.org/"
        exit 1
    }
}

Write-Info "Checking latest release from GitHub ($GitHubRepo)..."
$Headers = @{
    'Accept'     = 'application/vnd.github+json'
    'User-Agent' = 'Space-Explorer-Updater'
}
$Release = Invoke-RestMethod -Uri $ApiUrl -Headers $Headers -Method Get

$TagName = [string]$Release.tag_name
$LatestVer = Normalize-Version $TagName
$WinAsset = $Release.assets | Where-Object { $_.name -match '^Space-Explorer-Windows-.*\.7z$' } | Select-Object -First 1
$ShaAsset = $Release.assets | Where-Object { $_.name -eq 'SHA256.txt' } | Select-Object -First 1

if (-not $TagName -or -not $WinAsset) {
    Write-Err "Could not locate a Space-Explorer Windows (.7z) asset in the latest GitHub release."
    exit 1
}

$AssetName = [string]$WinAsset.name
$AssetUrl  = [string]$WinAsset.browser_download_url
Write-Info "Latest release:    v$LatestVer ($AssetName)"

if (($InstalledVer -eq $LatestVer) -and (-not $Force)) {
    Write-Ok "Space-Explorer is already up to date (v$InstalledVer)."
    exit 0
}

if ($Check) {
    Write-Info "Update available: $InstalledVer -> v$LatestVer"
    Write-Info "Run update.bat (or update.ps1 without -Check) to install it."
    exit 0
}

# Wait for calling game process to exit cleanly when handed off from in-game UI
if ($WaitPid -gt 0) {
    $callerProc = Get-Process -Id $WaitPid -ErrorAction SilentlyContinue
    if ($callerProc) {
        Write-Info "Waiting for Space-Explorer (PID $WaitPid) to close..."
        try {
            $exited = $callerProc.WaitForExit(15000)
            if (-not $exited) {
                Write-Err "Space-Explorer (PID $WaitPid) did not exit in time. Please close the game and retry."
                exit 1
            }
        } catch {
            # Process already exited between Get-Process and WaitForExit
        }
        Start-Sleep -Milliseconds 300
    }
}

# Refuse to overwrite while space_explorer.exe is running (Windows locks active executables)
$Running = Get-Process -Name 'space_explorer' -ErrorAction SilentlyContinue
if ($Running) {
    Write-Err "space_explorer.exe is currently running. Please close the game before updating."
    exit 1
}

# Create staging directory on the SAME drive/folder so Move-Item performs an instant atomic NTFS rename
$StagingDir = Join-Path $InstallDir (".update-staging-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
$BackupDir  = Join-Path $StagingDir 'backup'
$ExtractDir = Join-Path $StagingDir 'extracted'
$SwappedItems = New-Object System.Collections.Generic.List[string]
$SwapInProgress = $false

try {
    New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
    New-Item -ItemType Directory -Path $ExtractDir -Force | Out-Null

    Write-Info "Using archive extractor: $($Extractor.Path)"
    $ArchivePath = Join-Path $StagingDir $AssetName
    Write-Info "Downloading $AssetName..."
    Download-File -Url $AssetUrl -Destination $ArchivePath

    # Verify SHA256.txt when published in the release
    if ($SkipVerify) {
        Write-Warn "Skipping SHA-256 verification (-SkipVerify)."
    } elseif ($ShaAsset) {
        Write-Info "Downloading SHA256.txt and verifying archive integrity..."
        $ShaFilePath = Join-Path $StagingDir 'SHA256.txt'
        Download-File -Url ([string]$ShaAsset.browser_download_url) -Destination $ShaFilePath

        $ExpectedHash = $null
        foreach ($line in (Get-Content -Path $ShaFilePath)) {
            if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
                $hash = $Matches[1].ToLowerInvariant()
                $file = Split-Path -Leaf $Matches[2]
                if ($file -eq $AssetName) {
                    $ExpectedHash = $hash
                    break
                }
            }
        }

        if (-not $ExpectedHash) {
            throw "SHA256.txt did not contain an entry for '$AssetName'."
        }

        $ActualHash = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($ActualHash -ne $ExpectedHash) {
            throw "SHA-256 checksum mismatch for $AssetName! Expected: $ExpectedHash, Actual: $ActualHash"
        }
        Write-Ok ("SHA-256 verified ({0}...)." -f $ActualHash.Substring(0, 16))
    } else {
        Write-Warn "SHA256.txt is not attached to release $TagName; skipping checksum verification."
    }

    # Extract into staging directory BEFORE touching live installation
    Write-Info "Extracting archive to staging directory..."
    if ($Extractor.Kind -eq '7z') {
        & $Extractor.Path x -y "-o$ExtractDir" $ArchivePath | Out-Null
    } else {
        & $Extractor.Path -xf $ArchivePath -C $ExtractDir
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Archive extraction failed with exit code $LASTEXITCODE."
    }

    $NestedDir = Join-Path $ExtractDir 'Space-Explorer-Windows'
    if (Test-Path $NestedDir -PathType Container) {
        $PayloadDir = $NestedDir
    } else {
        $PayloadDir = $ExtractDir
    }

    # Validate extracted payload before swapping anything
    if (-not (Test-Path (Join-Path $PayloadDir 'space_explorer.exe') -PathType Leaf) -or
        -not (Test-Path (Join-Path $PayloadDir 'assets') -PathType Container)) {
        throw "Extracted archive is missing expected 'space_explorer.exe' or 'assets\' folder."
    }

    if (-not (Test-Path (Join-Path $PayloadDir 'VERSION.txt') -PathType Leaf)) {
        Set-Content -Path (Join-Path $PayloadDir 'VERSION.txt') -Value $LatestVer -NoNewline -Encoding ASCII
    }

    # Atomic in-place swap with automatic rollback on failure
    Write-Info "Applying update atomically..."
    $SwapInProgress = $true

    $SwapItem = {
        param([string]$Name)
        $src = Join-Path $PayloadDir $Name
        $dst = Join-Path $InstallDir $Name
        $bak = Join-Path $BackupDir  $Name
        if (-not (Test-Path $src)) { return }
        if (Test-Path $dst) {
            Move-Item -Path $dst -Destination $bak -Force
        }
        Move-Item -Path $src -Destination $dst -Force
        $SwappedItems.Add($Name)
    }

    # Swap assets directory and main binary first, then remaining bundled files, then updater scripts last
    & $SwapItem 'assets'
    & $SwapItem 'space_explorer.exe'
    & $SwapItem 'VERSION.txt'

    $Remaining = Get-ChildItem -Path $PayloadDir | Where-Object {
        $_.Name -notin @('assets', 'space_explorer.exe', 'VERSION.txt', 'update.ps1', 'update.bat')
    }
    foreach ($item in $Remaining) {
        & $SwapItem $item.Name
    }

    & $SwapItem 'update.ps1'
    & $SwapItem 'update.bat'

    $SwapInProgress = $false

    Write-Host ""
    Write-Ok "Updated Space-Explorer: $InstalledVer -> v$LatestVer"

    if ($Relaunch) {
        $GameExe = Join-Path $InstallDir 'space_explorer.exe'
        if (Test-Path $GameExe -PathType Leaf) {
            Write-Info "Relaunching Space-Explorer..."
            Start-Process -FilePath $GameExe -WorkingDirectory $InstallDir
        }
    }
} catch {
    Write-Err $_.Exception.Message
    if ($SwapInProgress) {
        Write-Warn "Update failed during file swap — rolling back to previous installation..."
        for ($i = $SwappedItems.Count - 1; $i -ge 0; $i--) {
            $name = $SwappedItems[$i]
            $dst = Join-Path $InstallDir $name
            $bak = Join-Path $BackupDir  $name
            if (Test-Path $dst) {
                Remove-Item -Path $dst -Recurse -Force -ErrorAction SilentlyContinue
            }
            if (Test-Path $bak) {
                Move-Item -Path $bak -Destination $dst -Force -ErrorAction SilentlyContinue
            }
        }
        Write-Warn "Rollback complete. Previous installation has been restored."
    }
    if ($PauseOnError) {
        Write-Host ""
        try { [void](Read-Host "Update failed. Press Enter to close") } catch {}
    }
    exit 1
} finally {
    if (Test-Path $StagingDir) {
        Remove-Item -Path $StagingDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
