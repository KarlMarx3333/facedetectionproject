# Creates a ZIP with POSIX-style entry paths (forward slashes), which is friendlier to non-Windows unpackers.

$dest = Join-Path (Get-Location).ProviderPath "code_only.zip"
if (Test-Path $dest) { Remove-Item $dest -Force }

$root = (Get-Location).ProviderPath.TrimEnd('\','/')

$excludeDirs  = @(".venv","venv","__pycache__", ".git",".mypy_cache",".pytest_cache",".ruff_cache","node_modules","dist","build")
$includeExts  = @("*.py","*.md","*.txt","*.qss","*.html","*.css","*.js","*.json","*.yml","*.yaml","*.toml","*.ini","*.cfg")

Add-Type -AssemblyName System.IO.Compression.FileSystem

$fs  = [System.IO.File]::Open($dest, [System.IO.FileMode]::Create, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
$zip = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create, $false)

try {
    $files =
        Get-ChildItem -LiteralPath $root -Recurse -File |
        Where-Object {
            $name = $_.Name
            $ok = $false
            foreach ($pat in $includeExts) { if ($name -like $pat) { $ok = $true; break } }
            $ok
        } |
        Where-Object {
            $rel = $_.FullName.Substring($root.Length + 1)
            $parts = $rel -split '[\\/]'
            -not ($excludeDirs | Where-Object { $parts -contains $_ })
        } |
        Sort-Object FullName

    foreach ($f in $files) {
        $rel = $f.FullName.Substring($root.Length + 1)

        # IMPORTANT: normalize to forward slashes for ZIP entry names
        $entryName = ($rel -replace '\\', '/')

        $entry = $zip.CreateEntry($entryName, [System.IO.Compression.CompressionLevel]::Optimal)

        # Optional: set Unix-ish perms (0644) to be nicer on Linux/macOS
        try { $entry.ExternalAttributes = (0x81A4 -shl 16) } catch {}

        $entry.LastWriteTime = $f.LastWriteTime

        $in  = [System.IO.File]::OpenRead($f.FullName)
        $out = $entry.Open()
        try { $in.CopyTo($out) } finally { $out.Dispose(); $in.Dispose() }
    }
}
finally {
    $zip.Dispose()
    $fs.Dispose()
}

Write-Host "Wrote $dest"
