using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Web.Script.Serialization;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.Wpf;

namespace CodexPet
{
    internal static class EntryPoint
    {
        [STAThread]
        private static int Main(string[] args)
        {
            var options = new Dictionary<string, string>(StringComparer.Ordinal);
            for (int i = 0; i + 1 < args.Length; i += 2)
                options.Add(args[i], args[i + 1]);
            string statusPath;
            options.TryGetValue("--status", out statusPath);
            var status = new HostStatus(statusPath);
            try
            {
                double width = Number(options, "--width", 320);
                double height = Number(options, "--height", 380);
                Rect area = SystemParameters.WorkArea;
                double left = Number(options, "--left", area.Right - width - 24);
                double top = Number(options, "--top", area.Bottom - height - 24);
                var preview = new Uri(options["--url"], UriKind.Absolute);
                string browserProfile = options["--profile"];
                var application = new Application();
                application.ShutdownMode = ShutdownMode.OnMainWindowClose;
                var window = new PetWindow(preview, browserProfile, status)
                {
                    Width = width, Height = height, Left = left, Top = top,
                    WindowStartupLocation = WindowStartupLocation.Manual,
                };
                application.Run(window);
                return window.ExitCode;
            }
            catch (Exception error)
            {
                status.Write("error", error.ToString());
                return 1;
            }
        }

        private static double Number(Dictionary<string, string> options, string name, double fallback)
        {
            string raw;
            return options.TryGetValue(name, out raw)
                ? Double.Parse(raw, CultureInfo.InvariantCulture) : fallback;
        }
    }

    internal sealed class HostStatus
    {
        private readonly string path;
        public readonly JavaScriptSerializer Json = new JavaScriptSerializer();

        public HostStatus(string path)
        {
            this.path = path;
        }

        public void Write(string type, object value)
        {
            if (String.IsNullOrEmpty(path)) return;
            var record = new { type = type, data = value };
            File.AppendAllText(path, Json.Serialize(record) + Environment.NewLine);
        }
    }

    internal sealed class PetWindow : Window
    {
        private const string PreviewBridge = @"
(() => {
    if (window.codexPetWindowBridge) return;
    const player = window.petPlayer;
    if (!player) {
        window.chrome.webview.postMessage({type: 'error', value: 'Preview has no window.petPlayer API'});
        return;
    }
    window.codexPetWindowBridge = true;
    const webview = window.chrome.webview;
    const send = (type, value) => webview.postMessage({type, value});
    const choices = id => Array.from(document.querySelectorAll('#' + id + ' option'),
        option => ({id: option.value, label: option.text}));
    player.ready.then(() => send('ready', {
        outfits: choices('outfit'), actions: choices('action'), snapshot: player.snapshot()
    })).catch(error => send('error', String(error)));
    document.addEventListener('petplayerstate', event => send('state', event.detail));
    webview.addEventListener('message', async event => {
        const {command, id} = event.data;
        try {
            if (command === 'outfit') await player.setOutfit(id);
            else if (command === 'play') await player.play(id);
            else if (command === 'stop') await player.stop();
            else return;
            send('command', {command, id, snapshot: player.snapshot()});
        } catch (error) {
            send('error', String(error));
        }
    });
})();";

        private readonly Uri preview;
        private readonly string browserProfile;
        private readonly HostStatus status;
        private readonly WebView2CompositionControl browser;
        private readonly ContextMenu menu = new ContextMenu();
        private readonly MenuItem outfits = new MenuItem { Header = "Outfits" };
        private readonly MenuItem actions = new MenuItem { Header = "Actions" };
        private bool ready;
        public int ExitCode { get; private set; }

        public PetWindow(Uri preview, string browserProfile, HostStatus status)
        {
            this.preview = preview;
            this.browserProfile = browserProfile;
            this.status = status;
            Title = "Codex Desktop Pet";
            WindowStyle = WindowStyle.None;
            ResizeMode = ResizeMode.NoResize;
            AllowsTransparency = true;
            Background = Brushes.Transparent;
            Topmost = true;
            ShowInTaskbar = false;

            browser = new WebView2CompositionControl { DefaultBackgroundColor = System.Drawing.Color.Transparent };
            Content = browser;
            menu.Items.Add(outfits);
            menu.Items.Add(actions);
            var stop = new MenuItem { Header = "Stop" };
            stop.Click += (sender, eventArgs) => PostCommand("stop", null);
            menu.Items.Add(stop);
            menu.Items.Add(new Separator());
            var close = new MenuItem { Header = "Close" };
            close.Click += (sender, eventArgs) => Close();
            menu.Items.Add(close);

            Loaded += Initialize;
            Closed += (sender, eventArgs) =>
            {
                browser.Dispose();
                status.Write("closed", null);
            };
            AddHandler(Mouse.PreviewMouseUpEvent, new MouseButtonEventHandler(OnMouseUp), true);
            AddHandler(Mouse.PreviewMouseDownEvent, new MouseButtonEventHandler(OnMouseDown), true);
        }

        private async void Initialize(object sender, RoutedEventArgs e)
        {
            try
            {
                Loaded -= Initialize;
                var environment = await CoreWebView2Environment.CreateAsync(null, browserProfile);
                await browser.EnsureCoreWebView2Async(environment);
                var core = browser.CoreWebView2;
                core.Settings.AreDefaultContextMenusEnabled = true;
                core.Settings.AreDevToolsEnabled = false;
                core.Settings.AreBrowserAcceleratorKeysEnabled = false;
                core.NavigationStarting += (obj, evt) => evt.Cancel = !SameOrigin(evt.Uri);
                core.NewWindowRequested += (obj, evt) => evt.Handled = true;
                core.ContextMenuRequested += (obj, evt) =>
                {
                    evt.Handled = true;
                    OpenMenu();
                };
                core.WebMessageReceived += OnWebMessage;
                core.ProcessFailed += (obj, evt) =>
                {
                    status.Write("processFailed", evt.ProcessFailedKind.ToString());
                };
                core.NavigationCompleted += OnNavigationCompleted;
                status.Write("window", new
                {
                    hwnd = new WindowInteropHelper(this).Handle.ToInt64(),
                    pid = System.Diagnostics.Process.GetCurrentProcess().Id,
                    runtime = environment.BrowserVersionString,
                });
                core.Navigate(preview.AbsoluteUri);
            }
            catch (Exception error)
            {
                Fail(error.ToString());
            }
        }

        private async void OnNavigationCompleted(object sender, CoreWebView2NavigationCompletedEventArgs e)
        {
            if (!e.IsSuccess)
            {
                Fail("Preview navigation: " + e.WebErrorStatus.ToString());
                return;
            }
            try
            {
                await browser.CoreWebView2.ExecuteScriptAsync(PreviewBridge);
            }
            catch (Exception error)
            {
                Fail(error.ToString());
            }
        }

        private bool SameOrigin(string value)
        {
            Uri candidate;
            return Uri.TryCreate(value, UriKind.Absolute, out candidate)
                && String.Equals(candidate.GetLeftPart(UriPartial.Authority), preview.GetLeftPart(UriPartial.Authority),
                   StringComparison.OrdinalIgnoreCase);
        }

        private void OnWebMessage(object sender, CoreWebView2WebMessageReceivedEventArgs e)
        {
            if (!SameOrigin(e.Source)) return;
            var envelope = (Dictionary<string, object>)status.Json.DeserializeObject(e.WebMessageAsJson);
            var type = (string)envelope["type"];
            object value = envelope["value"];
            if (type == "ready")
            {
                var choices = (Dictionary<string, object>)value;
                SetChoices(outfits, (System.Collections.IEnumerable)choices["outfits"], "outfit");
                SetChoices(actions, (System.Collections.IEnumerable)choices["actions"], "play");
                ready = true;
            }
            if (type == "error" && !ready)
            {
                Fail((string)value);
                return;
            }
            status.Write(type, value);
        }

        private void SetChoices(MenuItem menuItem, System.Collections.IEnumerable choices, string command)
        {
            menuItem.Items.Clear();
            foreach (object value in choices)
            {
                var choice = (Dictionary<string, object>)value;
                string id = (string)choice["id"];
                var option = new MenuItem { Header = (string)choice["label"] };
                option.Click += (sender, eventArgs) => PostCommand(command, id);
                menuItem.Items.Add(option);
            }
            menuItem.IsEnabled = menuItem.Items.Count > 0;
        }

        private void PostCommand(string command, string id)
        {
            if (!ready) return;
            var message = new { command = command, id = id };
            browser.CoreWebView2.PostWebMessageAsJson(status.Json.Serialize(message));
        }

        private void OnMouseUp(object sender, MouseButtonEventArgs e)
        {
            if (e.ChangedButton == MouseButton.Right)
            {
                OpenMenu();
                e.Handled = true;
            }
        }

        private void OnMouseDown(object sender, MouseButtonEventArgs e)
        {
            if (e.ChangedButton == MouseButton.Left && e.ButtonState == MouseButtonState.Pressed)
            {
                DragMove();
                e.Handled = true;
            }
        }

        private void OpenMenu()
        {
            if (menu.IsOpen) return;
            menu.PlacementTarget = browser;
            menu.Placement = System.Windows.Controls.Primitives.PlacementMode.MousePoint;
            menu.IsOpen = true;
            status.Write("menu", new { outfits = outfits.Items.Count, actions = actions.Items.Count });
        }

        private void Fail(string reason)
        {
            ExitCode = 1;
            status.Write("error", reason);
            Close();
        }
    }
}
