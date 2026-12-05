<#
.SYNOPSIS
    Install, remove, or control the Tarmac node agent on Windows as a Scheduled Task.

.DESCRIPTION
    Registers a "tarmac-agent" Scheduled Task that runs tarmac-windows-amd64.exe in
    agent mode with no console window and no third-party service wrapper (no NSSM).
    A small generated runner (tarmac-agent-run.cmd) restarts the agent 5 seconds
    after any exit and appends output to <InstallDir>\logs\tarmac-agent.log.

    -RunAs User   (default) runs as the current user with S4U logon: no stored
                  password, no window, starts whether or not you are signed in.
    -RunAs System runs as NT AUTHORITY\SYSTEM.

    Run from an elevated PowerShell (needed for S4U/SYSTEM tasks and the firewall rule):

      Set-ExecutionPolicy -Scope Process Bypass
      cd C:\tarmac
      .\tarmac-windows-amd64.exe init --mode agent --dir C:\tarmac\tarmac-config `
          --node gaming-pc --coordinator-url http://10.0.0.1:8092
      # copy the coordinator's secrets\cluster.key over C:\tarmac\tarmac-config\secrets\cluster.key
      # and set real engine/model paths in C:\tarmac\tarmac-config\recipes\*.yaml, then:
      .\install-service.ps1 -Node gaming-pc -Coordinator http://10.0.0.1:8092

    Manage it later:
      .\install-service.ps1 -Action Status
      .\install-service.ps1 -Action Stop       # or Start / Restart
      .\install-service.ps1 -Action Uninstall  # keeps tarmac-config and logs

.EXAMPLE
    .\install-service.ps1 -Node gaming-pc -Coordinator http://10.0.0.1:8092 -DataAddr http://192.168.1.50:8190

.EXAMPLE
    .\install-service.ps1 -RunAs System -Trigger Startup -Node render-box -Coordinator http://tarmac.lan:8092
#>
[CmdletBinding()]
param(
    [ValidateSet('Install', 'Uninstall', 'Start', 'Stop', 'Restart', 'Status')]
    [string]$Action = 'Install',

    # Node ID; must match the recipes' node and be lowercase [a-z0-9._-].
    [string]$Node = (($env:COMPUTERNAME.ToLowerInvariant() -replace '[^a-z0-9._-]+', '-').Trim('-._')),

    # Coordinator base URL the agent registers with.
    [string]$Coordinator = 'http://10.0.0.1:8092',

    # URL the coordinator dials back on. Default: this PC's primary IPv4 + the listen port.
    [string]$DataAddr = '',

    [string]$Listen = '0.0.0.0:8190',

    [string]$InstallDir = 'C:\tarmac',

    [string]$Binary = 'tarmac-windows-amd64.exe',

    # Directory created by `tarmac init --mode agent` (secrets\, recipes\, state\).
    [string]$ConfigDir = '',

    [ValidateSet('User', 'System')]
    [string]$RunAs = 'User',

    [ValidateSet('Startup', 'Logon')]
    [string]$Trigger = 'Startup',

    [string]$TaskName = 'tarmac-agent',

    # Skip the inbound firewall rule for the agent port.
    [switch]$NoFirewall
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not $ConfigDir) { $ConfigDir = Join-Path $InstallDir 'tarmac-config' }
$Exe        = Join-Path $InstallDir $Binary
$Runner     = Join-Path $InstallDir 'tarmac-agent-run.cmd'
$LogDir     = Join-Path $InstallDir 'logs'
$LogFile    = Join-Path $LogDir 'tarmac-agent.log'
$RuleName   = "Tarmac agent ($TaskName)"
$ListenPort = [int]($Listen -replace '^.*:', '')

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return ([Security.Principal.WindowsPrincipal]$id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-PrimaryIPv4 {
    $cfg = Get-NetIPConfiguration -ErrorAction SilentlyContinue |
        Where-Object { $_.IPv4DefaultGateway -and $_.NetAdapter.Status -eq 'Up' } |
        Select-Object -First 1
    if ($cfg) { return @($cfg.IPv4Address)[0].IPAddress }
    return $null
}

function Stop-AgentProcesses {
    # Stopping the task ends the runner; make sure the agent child goes with it.
    $name = [IO.Path]::GetFileNameWithoutExtension($Binary)
    Get-Process -Name $name -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and ($_.Path -ieq $Exe) } |
        Stop-Process -Force -ErrorAction SilentlyContinue
}

function Show-Status {
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if (-not $task) { Write-Host "Task '$TaskName' is not installed."; return }
    $info = Get-ScheduledTaskInfo -TaskName $TaskName
    Write-Host ("Task     : {0} ({1})" -f $TaskName, $task.State)
    Write-Host ("Runs as  : {0} [{1}]" -f $task.Principal.UserId, $task.Principal.LogonType)
    Write-Host ("Last run : {0} (result 0x{1:X})" -f $info.LastRunTime, $info.LastTaskResult)
    $name = [IO.Path]::GetFileNameWithoutExtension($Binary)
    $proc = Get-Process -Name $name -ErrorAction SilentlyContinue | Where-Object { $_.Path -ieq $Exe }
    Write-Host ("Agent    : {0}" -f $(if ($proc) { "running (PID $($proc.Id -join ', '))" } else { 'not running' }))
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 -Uri ("http://127.0.0.1:{0}/health" -f $ListenPort)
        Write-Host ("Health   : HTTP {0}" -f $r.StatusCode)
    } catch {
        Write-Host "Health   : no answer on port $ListenPort"
    }
    if (Test-Path $LogFile) {
        Write-Host "`nLast log lines ($LogFile):"
        Get-Content -Path $LogFile -Tail 15
    }
}

switch ($Action) {
    'Status' { Show-Status; return }

    'Start' { Start-ScheduledTask -TaskName $TaskName; Write-Host "Started $TaskName."; return }

    'Stop' {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Stop-AgentProcesses
        Write-Host "Stopped $TaskName."
        return
    }

    'Restart' {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Stop-AgentProcesses
        Start-ScheduledTask -TaskName $TaskName
        Write-Host "Restarted $TaskName."
        return
    }

    'Uninstall' {
        if (-not (Test-Admin)) { throw 'Run this from an elevated PowerShell (Run as administrator).' }
        if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
            Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        }
        Stop-AgentProcesses
        Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
        if (Test-Path $Runner) { Remove-Item -Force $Runner }
        Write-Host "Removed $TaskName. Kept $ConfigDir and $LogDir."
        return
    }
}

# ------------------------------------------------------------------ Install
if (-not (Test-Admin)) { throw 'Run this from an elevated PowerShell (Run as administrator).' }

if ($Node -notmatch '^[a-z0-9][a-z0-9._-]*$') { throw "Invalid -Node '$Node' (use lowercase letters, digits, '.', '_' or '-')." }
if ($Coordinator -notmatch '^https?://[^/]+') { throw "Invalid -Coordinator '$Coordinator' (want e.g. http://10.0.0.1:8092)." }
$Coordinator = $Coordinator.TrimEnd('/')
if ($DataAddr -and $DataAddr -notmatch '^https?://[^/\s]+$') { throw "Invalid -DataAddr '$DataAddr' (want e.g. http://192.168.1.50:8190)." }
if (-not (Test-Path $Exe)) { throw "Binary not found: $Exe (download tarmac-windows-amd64.exe from the GitHub release)." }

$ClusterKey = Join-Path $ConfigDir 'secrets\cluster.key'
$Recipes    = Join-Path $ConfigDir 'recipes'
$State      = Join-Path $ConfigDir "state\agent-$Node.json"
if (-not (Test-Path $ClusterKey)) { throw "Missing $ClusterKey. Run '$Binary init --mode agent --dir $ConfigDir' and copy the coordinator's cluster.key." }
if (-not (Test-Path $Recipes))    { Write-Warning "No recipes directory at $Recipes; the node will join but run no engines." }

if (-not $DataAddr) {
    $ip = Get-PrimaryIPv4
    if (-not $ip) { throw 'Could not detect a LAN IPv4 address; pass -DataAddr http://<this-pc-ip>:8190.' }
    $DataAddr = "http://${ip}:$ListenPort"
}

New-Item -ItemType Directory -Force -Path $LogDir, (Split-Path $State) | Out-Null

# Tighten ACLs on the entire install and config directories (binaries, wrapper script,
# recipes, and secrets) so non-admin local users cannot tamper with executables or recipes
# run by the Scheduled Task (prevents local privilege escalation when running as SYSTEM).
$account = if ($RunAs -eq 'System') { 'SYSTEM' } else { "$env:USERDOMAIN\$env:USERNAME" }
# Well-known SIDs (SYSTEM, Administrators) so this works on non-English Windows too.
foreach ($dir in @($InstallDir, $ConfigDir) | Select-Object -Unique) {
    if (Test-Path $dir) {
        & icacls.exe $dir /inheritance:r /grant:r "${account}:(OI)(CI)F" '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' /T /Q | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Warning "icacls could not tighten permissions on $dir." }
    }
}

# Restart loop with size-capped log (rotates at 10 MB). Plain cmd: no console window
# under S4U/SYSTEM, and stdout/stderr land in one file.
$runnerBody = @"
@echo off
rem Generated by install-service.ps1. Re-run the installer to change settings.
setlocal
cd /d "$InstallDir"
:loop
if exist "$LogFile" for %%F in ("$LogFile") do if %%~zF GTR 10485760 move /y "$LogFile" "$LogFile.1" >nul
echo [%DATE% %TIME%] starting tarmac agent >> "$LogFile"
"$Exe" agent --node $Node --coordinator $Coordinator --cluster-key "$ClusterKey" --recipes "$Recipes" --listen $Listen --data-addr $DataAddr --state "$State" >> "$LogFile" 2>&1
echo [%DATE% %TIME%] tarmac agent exited with code %ERRORLEVEL%, restarting in 5 s >> "$LogFile"
ping -n 6 127.0.0.1 >nul
goto loop
"@
Set-Content -Path $Runner -Value $runnerBody -Encoding Ascii

$taskAction = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\cmd.exe" -Argument "/d /c `"`"$Runner`"`"" -WorkingDirectory $InstallDir

if ($RunAs -eq 'System') {
    $principal = New-ScheduledTaskPrincipal -UserId 'NT AUTHORITY\SYSTEM' -LogonType ServiceAccount -RunLevel Highest
} else {
    $principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType S4U -RunLevel Limited
}

if ($Trigger -eq 'Logon') {
    $taskTrigger = if ($RunAs -eq 'System') { New-ScheduledTaskTrigger -AtLogOn } else { New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME" }
} else {
    $taskTrigger = New-ScheduledTaskTrigger -AtStartup
    $taskTrigger.Delay = 'PT30S' # let networking and GPU drivers come up
}

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -Priority 4 # normal process priority (the default 7 runs the agent and its engines below normal)

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Stop-AgentProcesses
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}
Register-ScheduledTask -TaskName $TaskName -Action $taskAction -Principal $principal -Trigger $taskTrigger `
    -Settings $settings -Description "Tarmac node agent ($Node -> $Coordinator)" | Out-Null

if (-not $NoFirewall) {
    Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    # Only the coordinator needs to reach the agent port: pin it when the URL has an IP literal.
    $coordHost = ([Uri]$Coordinator).Host
    $remote = if ($coordHost -as [Net.IPAddress]) { $coordHost } else { 'LocalSubnet' }
    New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -Action Allow -Protocol TCP `
        -LocalPort $ListenPort -RemoteAddress $remote -Program $Exe -Profile Domain, Private | Out-Null
    Write-Host "Firewall: inbound TCP $ListenPort allowed from $remote (Domain/Private networks)."
}

Start-ScheduledTask -TaskName $TaskName

Write-Host ''
Write-Host "Installed $TaskName as $account ($Trigger trigger)."
Write-Host "  node        $Node"
Write-Host "  coordinator $Coordinator"
Write-Host "  data-addr   $DataAddr"
Write-Host "  log         $LogFile"
Write-Host ''
Write-Host 'Check it:  .\install-service.ps1 -Action Status'
