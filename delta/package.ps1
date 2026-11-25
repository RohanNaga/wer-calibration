param(
    [string]$OutputPath,
    [string]$PythonExecutable = 'python'
)
$ErrorActionPreference = 'Stop'
$packageArguments = @((Join-Path $PSScriptRoot 'package.py'))
if ($OutputPath) { $packageArguments += @('--output', $OutputPath) }
& $PythonExecutable @packageArguments
if ($LASTEXITCODE -ne 0) { throw 'Delta bundle creation failed.' }
