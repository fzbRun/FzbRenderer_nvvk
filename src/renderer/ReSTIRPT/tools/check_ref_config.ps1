# 参考配置守卫：PathTracing 参考图不允许开 NEE（开 NEE 时 maxDepth 的物理含义 +1，
# 会比 ReSTIR_PT 的 depth3 多一跳）。跑参考之前先执行本脚本；退出码非 0 就不许继续。
#
# 用法：pwsh -File src\renderer\ReSTIRPT\tools\check_ref_config.ps1

$root = Join-Path $PSScriptRoot '..\..\..\..'
$xmlPath = Join-Path $root 'rendererInfo\rendererInfo.xml'
if (-not (Test-Path $xmlPath)) {
    Write-Host "MISSING: $xmlPath" -ForegroundColor Red
    exit 2
}

$xml = Get-Content $xmlPath -Raw
$isPt = $xml -match 'renderer\s+type\s*=\s*"PathTracing"'
$neeOn = $xml -match 'useNEE\s+value\s*=\s*"true"'
$maxDepth = if ($xml -match 'maxDepth\s+value\s*=\s*"(\d+)"') { $Matches[1] } else { '?' }

Write-Host ("renderer=PathTracing:{0}  useNEE=true:{1}  maxDepth:{2}" -f $isPt, $neeOn, $maxDepth)

if ($isPt -and $neeOn) {
    Write-Host "REFUSED: PathTracing 参考图必须 useNEE=false（NEE+maxDepth=D 等于纯 BSDF 的 D+1，比 PT depth3 多一跳）。" -ForegroundColor Red
    exit 1
}

if ($isPt -and $maxDepth -ne '3') {
    Write-Host "WARN: 纯 BSDF 参考应使用 maxDepth=3（直射+1弹射）；当前为 $maxDepth。" -ForegroundColor Yellow
}

Write-Host "OK: 参考配置合规" -ForegroundColor Green
exit 0
