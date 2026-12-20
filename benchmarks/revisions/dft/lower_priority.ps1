# Keeps every ORCA / xtb / MPI process of the DFT pipeline at BelowNormal priority so the desktop stays responsive.
# Exits when the pipeline's python process (id given as argument) has ended.
param([int]$PipelinePid)
while (Get-Process -Id $PipelinePid -ErrorAction SilentlyContinue) {
    Get-Process orca*, xtb*, smpd, mpiexec -ErrorAction SilentlyContinue |
        Where-Object { $_.PriorityClass -ne 'BelowNormal' -and $_.PriorityClass -ne 'Idle' } |
        ForEach-Object { try { $_.PriorityClass = 'BelowNormal' } catch {} }
    Start-Sleep -Seconds 10
}
