param([string]$Out, [string]$Stop)
"time,pid,start,ws_mb,peak_ws_mb,private_mb,peak_paged_mb,cpu_s,free_ram_mb,commit_used_mb,commit_limit_mb,pagefile_used_mb" | Out-File -Encoding utf8 $Out
while (-not (Test-Path $Stop)) {
  $os = Get-CimInstance Win32_OperatingSystem
  $pf = (Get-CimInstance Win32_PageFileUsage | Measure-Object CurrentUsage -Sum).Sum
  $free = [int]($os.FreePhysicalMemory/1KB)
  $cu = [int](($os.TotalVirtualMemorySize - $os.FreeVirtualMemory)/1KB); $cl = [int]($os.TotalVirtualMemorySize/1KB)
  $t = Get-Date -Format "HH:mm:ss"
  Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.WorkingSet64 -gt 50MB } | ForEach-Object {
    "{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10},{11}" -f $t,$_.Id,$_.StartTime.ToString("HH:mm:ss"),[int]($_.WorkingSet64/1MB),[int]($_.PeakWorkingSet64/1MB),[int]($_.PrivateMemorySize64/1MB),[int]($_.PeakPagedMemorySize64/1MB),[int]$_.CPU,$free,$cu,$cl,$pf | Out-File -Append -Encoding utf8 $Out
  }
  Start-Sleep -Seconds 5
}
