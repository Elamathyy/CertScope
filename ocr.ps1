$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1

function Read-AsyncResult($operation, $type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    return $task.GetAwaiter().GetResult()
}

$recognizers = @([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | Where-Object LanguageTag -Match '^(en|ta)-' | Group-Object { $_.LanguageTag.Split('-')[0] } | ForEach-Object {
    [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($_.Group[0])
})
if ($recognizers.Count -eq 0) { throw 'Windows OCR needs an installed English or Tamil OCR language pack.' }
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::WriteLine('{"ready":true}')
while ($null -ne ($line = [Console]::ReadLine())) {
    $stream = $writer = $bitmap = $null
    try {
        $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
        $writer = New-Object Windows.Storage.Streams.DataWriter($stream)
        $writer.WriteBytes([Convert]::FromBase64String($line))
        $null = Read-AsyncResult ($writer.StoreAsync()) ([uint32])
        $null = $writer.DetachStream()
        $stream.Seek(0)
        $decoder = Read-AsyncResult ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Read-AsyncResult ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $rows = @(foreach ($recognizer in $recognizers) {
            $result = Read-AsyncResult ($recognizer.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            foreach ($ocrLine in $result.Lines) {
                if ($ocrLine.Words.Count -eq 0) { continue }
                $left = [double]::PositiveInfinity
                $top = [double]::PositiveInfinity
                $right = 0.0
                $bottom = 0.0
                foreach ($word in $ocrLine.Words) {
                    $rect = $word.BoundingRect
                    $left = [Math]::Min($left, $rect.X)
                    $top = [Math]::Min($top, $rect.Y)
                    $right = [Math]::Max($right, ($rect.X + $rect.Width))
                    $bottom = [Math]::Max($bottom, ($rect.Y + $rect.Height))
                }
                if ($recognizer.RecognizerLanguage.LanguageTag -like 'ta-*' -and $ocrLine.Text -notmatch '[\u0B80-\u0BFF]') { continue }
                ,@(@(@($left,$top),@($right,$top),@($right,$bottom),@($left,$bottom)), $ocrLine.Text, 1.0)
            }
        })
        [Console]::WriteLine((ConvertTo-Json -Compress -Depth 7 -InputObject @{ rows = $rows }))
    } catch {
        [Console]::WriteLine((ConvertTo-Json -Compress -InputObject @{ error = $_.Exception.Message }))
    } finally {
        if ($null -ne $bitmap) { $bitmap.Dispose() }
        if ($null -ne $writer) { $writer.Dispose() }
        if ($null -ne $stream) { $stream.Dispose() }
    }
}
