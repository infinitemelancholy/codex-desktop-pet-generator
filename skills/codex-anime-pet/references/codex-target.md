# Existing Codex host target

Read this at host binding, preview deployment, install, or rollback time.

## Identity and authority

CharacterId identifies the created character. HostId identifies the user's existing Codex desktop-pet host. Discover the actual target and preserve its identity; do not derive HostId from the character name, reuse a hardcoded character ID, create registrations during binding, or invoke cloud Pets tools. If multiple existing hosts could be intended and context does not identify one, ask the user to select the target before installing.

## Local gallery card

A player mounted on an existing host leaves the built-in companion visible in Settings.
When a local companion entry is requested, render a reviewed outfit with
`vrm-card --library <library> --revision <revision> --outfit <outfit> --id <slug> --name <name> --description <text> --output <staging-root>`.
Inspect the generated PNG. Both V2 layouts have 8 columns, 11 rows and 16
clockwise directions in the last two rows. Choose the target validator's convention.

- The default `--layout codex` uses a separate neutral pose in row 0, column 6
  for the local hatch-pet validator. Columns are zero-based.
- `--layout work-pets` uses the first idle frame for neutral and leaves columns
  6 and 7 transparent for the Work Pets validator. This only writes local files.
Copy the two files together into a new `<CODEX_HOME>/pets/<slug>` directory
(default `~/.codex/pets/<slug>`). Keep existing entries intact. Refresh My companions,
select the new card and use `inspect-host` to discover its actual host ID.
The card plays standard states on its own. Switching outfits and playing custom
dances use the separate local player bound to that selected host.

## Visible player

Use the CLI's supported local host adapter and exact `install --help` arguments. Preserve existing authorization across continuation turns. An install command's availability does not itself establish that the candidate passed visual review.

With the Codex desktop pet visible, run `pet.py inspect-host` to discover the
current `hostId` for `package`, `review-native` and `install`. The command reads the active owner
and window bounds without changing the host. When the owner is `other-player`,
stop that player's helper before installing and retain its restart command for
rollback.

The adapter connects to the local debugger on port 49305. Start the Windows
client with `--remote-debugging-port=49305 --remote-debugging-address=127.0.0.1`
after quitting the previous client session, including its tray process.

## Preview

`preview` serves a frozen revision's manifest, assets, rendering modules, and provenance through a read-only loopback viewer. Use the action selector, background switch, normal-size display, play/pause, and seek controls to examine the complete requested scope. Keep resources bound to the selected revision.

Do not add upload routes, a job API, provider credentials, a generation service, or a web workbench. The conversation supplies inputs and decisions; the CLI stores progress and constructs artifacts.

Use `review-native` for physical observation before recording native gates.
Leave the native sprite visible and run the command with the frozen revision
and exact host ID. It keeps the trial in the foreground until the duration
expires or it is interrupted. Its receipt records the exported payload hashes,
the actual window, renderer snapshots, and the original sprite's restoration.
If the user changes the selected host during review, the command reports a
failed observation and preserves the new selection. The installation
registry, installed revision, and gate ledger stay unchanged.
Native review can select outfits and authored actions and observe pointer
interactions. Repeat `--yaw <degrees>` to inspect specified directions in the
native window using the preview's camera convention. `--seconds` applies to
each direction. The receipt records the frames drawn per direction and a
PNG of the model canvas with its hash. The actor clock continues through
direction changes. Review a finite action at each direction in its own run.
Build a fresh revision with the current runtime before using `--yaw` on an
older package.

## Installation

Before changing the host, identify the candidate revision, actual host, passed scope, and current installed files. Freeze the package and retain a usable previous version outside the repository. Apply only the reviewed scope, then inspect the actual Codex host and verify the installed revision and assets. Exercise its intended action/interaction behavior at desktop size.

For an action that plays as a video overlay, check its proportions in the
visible host. With square-pixel video intended to fill its element, divide
the displayed width by `videoWidth` and the displayed height by `videoHeight`.
The two scale factors should agree within layout rounding. A host stylesheet
can cap just the video's width. Compare a matching frame at desktop size and
play through the transition back to idle.

Record the candidate revision, HostId, backup/rollback location, applied file hashes, and post-install observations. Keep connection/provenance evidence distinct from visible animation evidence. If the host is unavailable, retain the package and pending install state; do not mark installation successful or silently bind a different host.

The installer records `ready.initialNativeWindow` when the player first draws
in the existing host. For Electron overlays outside Chromium's window registry,
the Windows adapter identifies the visible tool window by debugger process and
renderer client size. The record includes the measured window bounds and their
source. Animation quality and any requested window resizing require their own
review.

While the helper is running, closing the overlay moves it to `waiting-host`.
Opening the same host reconnects the installed revision and records new window
bounds. Keep the helper running until rollback or replacement.

For `rollback`, use the retained installation receipt and verify the restored host. Do not reset the development checkout, delete private generations, or replace newer unrelated work as a rollback mechanism.
