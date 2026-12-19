# Keep the FedCD Trust-IoV episode suite controller running without supervision.
# Session continuation (12-hour segments) is handled by automate_suite.py itself.
# This loop restarts the controller after a GPU quota pause, a full backup disk,
# or an unexpected exit. It stops when the suite completes, a case is BLOCKED,
# or another account holder takes over the suite with the handoff command.
param(
    [Parameter(Mandatory = $true)][string]$Directory,
    [int]$QuotaWaitMinutes = 60,
    [int]$ErrorWaitMinutes = 10
)

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Python = Join-Path $Root '.venv-kaggle\Scripts\python.exe'
$Suite = Join-Path $PSScriptRoot 'automate_suite.py'
$StatusFile = Join-Path $Directory 'suite_status.json'
$LogFile = Join-Path $Directory 'unattended.log'

if (-not $env:KAGGLE_API_TOKEN) { throw 'Enter your Kaggle token in this PowerShell session first.' }
if (-not (Test-Path $StatusFile)) { throw "Prepare the suite first: $StatusFile was not found." }

# The wrapper reports quota pauses itself instead of the controller's blocking dialog.
$env:DACN_KAGGLE_NO_DIALOG = '1'

function Write-Log([string]$Message) {
    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

function Show-Alert([string]$Message) {
    # A separate process shows the dialog so the loop keeps running while nobody clicks it.
    $text = $Message.Replace("'", "''")
    $command = "Add-Type -AssemblyName PresentationFramework; [void][System.Windows.MessageBox]::Show('$text', 'DACN Kaggle')"
    Start-Process -FilePath 'powershell.exe' -ArgumentList '-NoProfile', '-Command', $command -WindowStyle Hidden
}

function Read-Status {
    $raw = Get-Content -Path $StatusFile -Raw | ConvertFrom-Json
    if (-not $raw.owner) {
        $plan = Get-Content -Path (Join-Path $Directory 'suite_plan.json') -Raw | ConvertFrom-Json
        $raw | Add-Member -NotePropertyName owner -NotePropertyValue $plan.owner
    }
    return $raw
}

$Owner = (Read-Status).owner
Write-Log "Unattended controller started for $Directory on account $Owner"
$quotaAnnounced = $false
$done = $false
while (-not $done) {
    & $Python -B $Suite run --directory $Directory --submit --resume-after-quota
    $code = $LASTEXITCODE
    $status = Read-Status
    $phase = $status.phase
    $progress = '{0}/{1}' -f $status.completed, $status.total
    if ($status.owner -ne $Owner) {
        Write-Log "The suite was handed off from $Owner to $($status.owner); this window stops. Start the controller in the new owner's session."
        $done = $true
    } elseif ($phase -eq 'RETIRED') {
        Write-Log "The suite was retired ($progress finished here); this window stops."
        $done = $true
    } elseif ($phase -eq 'COMPLETE') {
        Write-Log "Suite complete ($progress)."
        Show-Alert "FedCD Trust-IoV episode suite complete ($progress)."
        $done = $true
    } elseif ($phase -eq 'BLOCKED') {
        Write-Log "Stopped: case $($status.active_case) is BLOCKED ($progress). Inspect its state.json."
        Show-Alert "FedCD suite stopped: case $($status.active_case) is BLOCKED. Inspect its state.json in $Directory."
        $done = $true
    } elseif ($phase -eq 'QUOTA_EXHAUSTED') {
        if (-not $quotaAnnounced) {
            if ($status.next_owner) {
                $who = "Next account holder: $($status.next_owner). They sign in on this computer and run handoff."
            } else {
                $who = "No next account is listed in rotation.json. Add one, or wait for $Owner's quota to reset."
            }
            Write-Log "GPU quota of $Owner exhausted ($progress). $who"
            Show-Alert "Kaggle GPU quota of $Owner is exhausted ($progress cases done). $who"
            $quotaAnnounced = $true
        }
        Write-Log "Waiting for quota; checking again in $QuotaWaitMinutes minutes."
        Start-Sleep -Seconds ($QuotaWaitMinutes * 60)
    } elseif ($phase -eq 'WAITING_FOR_SPACE') {
        Write-Log "Not enough local disk space for the backup ($progress); free space, retrying in $ErrorWaitMinutes minutes."
        Start-Sleep -Seconds ($ErrorWaitMinutes * 60)
    } else {
        $quotaAnnounced = $false
        Write-Log "Controller exited (exit code $code, phase $phase, $progress); reconnecting in $ErrorWaitMinutes minutes."
        Start-Sleep -Seconds ($ErrorWaitMinutes * 60)
    }
}
