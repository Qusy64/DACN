# Run this on YOUR LAPTOP, never inside the workstation's SSH shell.
param(
    [Parameter(Mandatory=$true)][string]$Server,
    [Parameter(Mandatory=$true)][string]$UserName,
    [Parameter(Mandatory=$true)][string]$RemoteRoot,
    [Parameter(Mandatory=$true)][string]$RunId,
    [string]$BackupRoot = 'C:\Users\vanqu\Hoc_tap\DACN\HPC_Backups',
    [string]$RemotePython = 'python3',
    [string]$LocalPython = 'python',
    [switch]$ClearRemote
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
# Whitelist remote shell arguments; credentials stay in your SSH agent/client.
if ($Server -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$' -or
    $UserName -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]*$' -or
    $RemoteRoot -notmatch '^/datastore/[A-Za-z0-9_./-]+$' -or
    $RemotePython -notmatch '^[A-Za-z0-9_./-]+$' -or
    $RunId -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$' -or
    $RemoteRoot.Split('/') -contains '..') {
    throw 'Invalid remote arguments. Use an SSH config alias for custom ports/jump hosts.'
}
$peer = "$UserName@$Server"
$remoteTool = "$RemoteRoot/tools/manage.py"
$sealCommand = "$RemotePython '$remoteTool' seal --root '$RemoteRoot' --run-id '$RunId'"
$sealText = & ssh $peer $sealCommand
if ($LASTEXITCODE -ne 0) { throw 'Remote job is not ready to seal; no files were deleted.' }
$sealed = ($sealText -join "`n") | ConvertFrom-Json
$root = [System.IO.Path]::GetFullPath($BackupRoot)
$campaign = Join-Path $root 'FedSA_DAGSNet_seed42'
$receipts = Join-Path $campaign 'receipts'
New-Item -ItemType Directory -Force -Path $receipts | Out-Null
$destination = Join-Path $campaign $RunId
$verifier = Join-Path $PSScriptRoot 'tools\manage.py'
if (-not (Test-Path -LiteralPath $destination)) {
    $stage = Join-Path $campaign ('.incoming_' + $RunId + '_' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $stage | Out-Null
    $success = $false
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        & scp -r "${peer}:$RemoteRoot/runs/$RunId" $stage
        if ($LASTEXITCODE -eq 0) { $success = $true; break }
        if ($attempt -lt 3) { Start-Sleep -Seconds 3 }
    }
    if (-not $success) { throw "Transfer failed. Partial files retained at $stage; remote files retained." }
    $downloaded = Join-Path $stage $RunId
    $verificationText = & $LocalPython $verifier verify --directory $downloaded
    if ($LASTEXITCODE -ne 0) { throw 'Checksum verification failed; remote files retained.' }
    $verification = ($verificationText -join "`n") | ConvertFrom-Json
    if ($verification.manifest_sha256 -ne $sealed.manifest_sha256) { throw 'Remote/local manifests differ.' }
    $stageAbsolute = [System.IO.Path]::GetFullPath($stage).TrimEnd('\') + '\'
    $sourceAbsolute = [System.IO.Path]::GetFullPath($downloaded)
    $campaignAbsolute = [System.IO.Path]::GetFullPath($campaign).TrimEnd('\') + '\'
    $destinationAbsolute = [System.IO.Path]::GetFullPath($destination)
    if (-not $sourceAbsolute.StartsWith($stageAbsolute, [System.StringComparison]::OrdinalIgnoreCase) -or
        -not $destinationAbsolute.StartsWith($campaignAbsolute, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'Move targets escaped the named backup directory.'
    }
    Move-Item -LiteralPath $downloaded -Destination $destination
    Remove-Item -LiteralPath $stage # Empty directory only; no recursive removal.
}
$receipt = Join-Path $receipts "$RunId.json"
& $LocalPython $verifier verify --directory $destination --receipt $receipt
if ($LASTEXITCODE -ne 0) { throw 'Final backup verification failed.' }
$verified = Get-Content -Raw -LiteralPath $receipt | ConvertFrom-Json
if ($verified.manifest_sha256 -ne $sealed.manifest_sha256) { throw 'Existing backup differs from this remote job.' }
& scp $receipt "${peer}:$RemoteRoot/receipts/$RunId.json"
if ($LASTEXITCODE -ne 0) { throw 'Verified locally, but receipt upload failed; remote files retained.' }
Write-Host "Verified backup: $destination"
if ($ClearRemote) {
    $hash = $verified.manifest_sha256
    $cleanCommand = "$RemotePython '$remoteTool' clean --root '$RemoteRoot' --run-id '$RunId' --manifest-sha256 '$hash'"
    & ssh $peer $cleanCommand
    if ($LASTEXITCODE -ne 0) { throw 'Cleanup refused; inspect the remote error. Local backup remains available.' }
} else {
    Write-Host 'Remote files retained. Repeat with -ClearRemote after reviewing the backup to clear this exact run.'
}
