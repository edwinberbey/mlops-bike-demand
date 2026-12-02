# Phase 0: checks the environment on Windows. Run in PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1
Write-Host "== Docker ==" -ForegroundColor Cyan
docker --version
docker compose version
Write-Host "`n== Memory and CPUs assigned to Docker ==" -ForegroundColor Cyan
docker info --format "CPUs: {{.NCPU}}  Memory: {{.MemTotal}} bytes"
Write-Host "`n== WSL ==" -ForegroundColor Cyan
wsl --status
wsl -l -v
Write-Host "`n== Python and Git ==" -ForegroundColor Cyan
python --version
git --version
Write-Host "`n== Container test ==" -ForegroundColor Cyan
docker run --rm hello-world
