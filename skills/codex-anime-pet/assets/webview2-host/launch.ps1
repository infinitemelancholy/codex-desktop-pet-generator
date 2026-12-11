param(
    [Parameter(Mandatory=$true)][uri] $Url,
    [ValidateRange(80,1600)][int] $Width = 320,
    [ValidateRange(80,1600)][int] $Height = 380,
    [int] $Left,
    [int] $Top,
    [string] $UserDataFolder,
    [string] $StatusFile,
    [string] $SdkDirectory
)

$ErrorActionPreference = 'Stop'
# A Python caller can inherit another PowerShell edition's module search order.
$env:PSModulePath = (Join-Path $PSHOME 'Modules') + [IO.Path]::PathSeparator + $env:PSModulePath
if ($Url.Scheme -ne 'http' -or -not $Url.IsLoopback -or $Url.UserInfo) {
    throw 'Use the HTTP loopback URL returned by vrm-preview.'
}
if ([IntPtr]::Size -ne 8 -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
    throw 'Use 64-bit Windows PowerShell on an x64 host.'
}

$cache = Join-Path $env:LOCALAPPDATA 'CodexPetGenerator\webview2-host'
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$sdkVersion = '1.0.4370.26'
$corePath = 'lib/net462/Microsoft.Web.WebView2.Core.dll'
$controlPath = 'lib/net462/Microsoft.Web.WebView2.Wpf.dll'
$loaderPath = 'runtimes/win-x64/native/WebView2Loader.dll'
if (-not $SdkDirectory) {
    $SdkDirectory = Join-Path $cache "sdk-$sdkVersion"
    $missingFiles = $corePath,$controlPath,$loaderPath | Where-Object {
        -not [IO.File]::Exists((Join-Path $SdkDirectory $_))
    }
    if ($missingFiles) {
        New-Item -ItemType Directory -Path $cache -Force | Out-Null
        $download = Join-Path $cache "webview2-$sdkVersion.nupkg"
        $expected = '1C0DACAC84B70109B3FD42F90C53A0BA942ABC3A87590D7A4E0CCD86E4A06CF4'
        $primary = "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$sdkVersion/microsoft.web.webview2.$sdkVersion.nupkg"
        if (-not [IO.File]::Exists($download) -or
                (Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash -ne $expected) {
            & curl.exe --fail --silent --show-error --location --connect-timeout 15 --max-time 150 --retry 1 $primary --output $download
            if ($LASTEXITCODE -ne 0) { throw "Could not download Microsoft WebView2 SDK $sdkVersion." }
        }
        if ((Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash -ne $expected) {
            throw 'The WebView2 SDK package hash did not match.'
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [IO.Compression.ZipFile]::OpenRead($download)
        try {
            foreach ($member in @($corePath,$controlPath,$loaderPath)) {
                $destination = Join-Path $SdkDirectory $member
                New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
                [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry($member), $destination, $true)
            }
        } finally {
            $archive.Dispose()
            Remove-Item -LiteralPath $download
        }
    }
}

$source = Join-Path $PSScriptRoot 'Host.cs'
$core = Join-Path $SdkDirectory $corePath
$control = Join-Path $SdkDirectory $controlPath
$loader = Join-Path $SdkDirectory $loaderPath
$binaryKey = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.Substring(0,16)
$build = Join-Path $cache "bin-$sdkVersion-$binaryKey"
New-Item -ItemType Directory -Path $build -Force | Out-Null
$exe = Join-Path $build 'CodexPetHost.exe'
if (-not [IO.File]::Exists($exe)) {
    $references = @(
        (Join-Path $framework 'WPF\PresentationCore.dll'),
        (Join-Path $framework 'WPF\PresentationFramework.dll'),
        (Join-Path $framework 'WPF\WindowsBase.dll'),
        (Join-Path $framework 'System.Xaml.dll'),
        (Join-Path $framework 'System.Drawing.dll'),
        (Join-Path $framework 'System.Web.Extensions.dll'),
        $core, $control
    )
    $flags = $references | ForEach-Object { "/reference:$_" }
    Copy-Item -LiteralPath $core,$control,$loader -Destination $build
    & (Join-Path $framework 'csc.exe') /nologo /target:winexe /platform:x64 /optimize+ "/out:$exe" @flags $source
    if ($LASTEXITCODE -ne 0) { throw 'Could not compile the desktop-pet WebView2 host.' }
}

if (-not $UserDataFolder) {
    $UserDataFolder = Join-Path $cache 'profile'
}
Add-Type -AssemblyName System.Web
$preview = [UriBuilder]::new($Url)
$query = [System.Web.HttpUtility]::ParseQueryString($preview.Query)
$query.Set('embedded', '1')
$preview.Query = $query.ToString()
$parameters = @('--url', $preview.Uri.AbsoluteUri, '--profile', [IO.Path]::GetFullPath($UserDataFolder), '--width', $Width, '--height', $Height)
if ($PSBoundParameters.ContainsKey('Left')) { $parameters += @('--left',$Left) }
if ($PSBoundParameters.ContainsKey('Top')) { $parameters += @('--top',$Top) }
if ($StatusFile) { $parameters += @('--status',[IO.Path]::GetFullPath($StatusFile)) }

$env:WEBVIEW2_DEFAULT_BACKGROUND_COLOR = '00000000'
$arguments = $parameters | ForEach-Object {
    $value = [string]$_
    '"' + ($value -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}
$processInfo = New-Object System.Diagnostics.ProcessStartInfo($exe, ($arguments -join ' '))
$processInfo.UseShellExecute = $false
$process = [System.Diagnostics.Process]::Start($processInfo)
$result = 1
try {
    $process.WaitForExit()
    $result = $process.ExitCode
} finally {
    $process.Dispose()
}
exit $result
