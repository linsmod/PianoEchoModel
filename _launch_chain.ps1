$cmd = '"H:\Python\Python310\python.exe" "F:\PianoLLM\_chain_pipeline.py"'
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmd
    CurrentDirectory = 'F:\PianoLLM'
} | Select-Object ProcessId, ReturnValue | Format-List
