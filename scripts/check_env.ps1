# Fase 0: verifica el entorno en Windows. Ejecutar en PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1
Write-Host "== Docker ==" -ForegroundColor Cyan
docker --version
docker compose version
Write-Host "`n== Memoria y CPUs asignadas a Docker ==" -ForegroundColor Cyan
docker info --format "CPUs: {{.NCPU}}  Memoria: {{.MemTotal}} bytes"
Write-Host "`n== WSL ==" -ForegroundColor Cyan
wsl --status
wsl -l -v
Write-Host "`n== Python y Git ==" -ForegroundColor Cyan
python --version
git --version
Write-Host "`n== Prueba de contenedor ==" -ForegroundColor Cyan
docker run --rm hello-world
