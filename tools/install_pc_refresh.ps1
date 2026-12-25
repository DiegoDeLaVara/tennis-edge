# Creates the hourly "Tennis Edge refresh" task for this Windows user. Run with -Remove to delete it.
param([switch]$Remove)
$name = "Tennis Edge refresh"
if ($Remove) { Unregister-ScheduledTask -TaskName $name -Confirm:$false; "Removed $name"; return }

$root = Split-Path $PSScriptRoot -Parent
$action = New-ScheduledTaskAction -Execute "$root\.venv\Scripts\pythonw.exe" -Argument "tools\pc_refresh.py" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes(23) -RepetitionInterval (New-TimeSpan -Hours 1)
# Runs only while signed in, never wakes the PC, and never starts a second copy.
$settings = New-ScheduledTaskSettingsSet -Priority 5 -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 35)
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force `
    -Description "Refreshes Tennis Edge on this PC and publishes the finished page to Cloudflare about once an hour." | Out-Null
"Installed $name"
