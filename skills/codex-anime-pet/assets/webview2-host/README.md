# Windows WebView2 pet host

This borderless WPF desktop window hosts the same loopback preview served by the VRM player. Transparent viewport pixels compose with applications behind the window. Drag the visible character to move the window. Right-click it for outfit selection, action playback, Stop, and Close.

Start the existing preview and pass its printed URL to the launcher. The host selects the preview's embedded layout.

    powershell.exe -NoProfile -STA -File launch.ps1 -Url "http://127.0.0.1:53548/index.html?manifest=manifest.json"

Optional Width, Height, Left, and Top values specify Windows device-independent coordinates. UserDataFolder selects an isolated Evergreen profile. StatusFile receives JSON Lines records for the window, player readiness, commands, action completion, and closure. The launcher waits for the host and returns its exit code.

The x64 launcher uses the Windows .NET Framework compiler and the installed Microsoft Edge WebView2 Evergreen Runtime. When SdkDirectory is omitted, the launcher fetches the pinned Microsoft NuGet SDK on first use and stores it in the current user's CodexPetGenerator cache. SdkDirectory can point to a local extracted copy of that package for offline use.

The host uses Microsoft's WPF WebView2 composition control. It loads the regular VRM preview and forwards menu selections through its existing window.petPlayer interface. [Microsoft WebView2 WPF documentation](https://learn.microsoft.com/en-us/microsoft-edge/webview2/platforms/wpf) · [Microsoft WPF composition sample](https://github.com/MicrosoftEdge/WebView2Samples/tree/main/SampleApps/WebView2WpfBrowser)
