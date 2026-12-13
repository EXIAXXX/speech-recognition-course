$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskRevision = '911407f4214e0e1d82085af863093ec0b66f9cd6'
$taskFolder = Join-Path $taskRoot ('data\models\whisper_base_en\' + $taskRevision)
New-Item -ItemType Directory -Path $taskFolder -Force | Out-Null
$taskMetadata = Invoke-RestMethod -Uri ('https://hf-mirror.com/api/models/openai/whisper-base.en/revision/' + $taskRevision + '?blobs=true') -TimeoutSec 30
if ($taskMetadata.sha -ne $taskRevision) { throw 'Revision mismatch' }
$taskMetadata | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath (Join-Path $taskFolder 'metadata.json') -Encoding UTF8
$taskNames = @('README.md','config.json','generation_config.json','model.safetensors','preprocessor_config.json','tokenizer_config.json','tokenizer.json','vocab.json','merges.txt','normalizer.json','added_tokens.json','special_tokens_map.json')
$taskVerified = @{}
foreach ($taskName in $taskNames) {
    $taskEntry = $taskMetadata.siblings | Where-Object { $_.rfilename -eq $taskName }
    if (-not $taskEntry) { throw ('Missing upstream file: ' + $taskName) }
    $taskDest = Join-Path $taskFolder $taskName
    if (-not (Test-Path -LiteralPath $taskDest)) {
        $taskPending = $taskDest + '.download'
        Invoke-WebRequest -Uri ('https://hf-mirror.com/openai/whisper-base.en/resolve/' + $taskRevision + '/' + $taskName + '?download=true') -OutFile $taskPending -TimeoutSec 300
        if ((Get-Item -LiteralPath $taskPending).Length -ne $taskEntry.size) { throw ('Size mismatch: ' + $taskName) }
        if ($taskEntry.lfs.sha256) {
            if ((Get-FileHash -LiteralPath $taskPending -Algorithm SHA256).Hash.ToLowerInvariant() -ne $taskEntry.lfs.sha256) { throw ('Hash mismatch: ' + $taskName) }
        }
        Move-Item -LiteralPath $taskPending -Destination $taskDest
    }
    if ((Get-Item -LiteralPath $taskDest).Length -ne $taskEntry.size) { throw ('Existing size mismatch: ' + $taskName) }
    $taskHash = (Get-FileHash -LiteralPath $taskDest -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($taskEntry.lfs.sha256 -and $taskHash -ne $taskEntry.lfs.sha256) { throw ('Existing hash mismatch: ' + $taskName) }
    $taskVerified[$taskName] = @{bytes=$taskEntry.size;sha256=$taskHash}
    @{file=$taskName;complete=$true;time_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskFolder 'download_progress.json') -Encoding UTF8
    Write-Output ('Verified ' + $taskName)
}
@{repository='openai/whisper-base.en';revision=$taskRevision;files=$taskVerified;role='Independent recognizer weights, never used for acoustic model training';cloud_used=$false} | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $taskFolder 'source.json') -Encoding UTF8
