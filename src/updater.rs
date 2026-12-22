use bevy::prelude::*;
use bevy::window::{CursorGrabMode, PrimaryWindow};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Mutex};

pub const GITHUB_REPO: &str = "LarmeedLS/Space-Explorer";
pub const RELEASES_API_URL: &str =
    "https://api.github.com/repos/LarmeedLS/Space-Explorer/releases/latest";
pub const RELEASES_PAGE_URL: &str =
    "https://github.com/LarmeedLS/Space-Explorer/releases/latest";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Metadata describing an available newer GitHub Release detected in the background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseUpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub tag_name: String,
    pub release_url: String,
    pub updater_script_path: Option<PathBuf>,
}

/// Structured outcome from the one-shot background update check thread for clear logging.
#[derive(Debug, Clone)]
enum UpdateCheckOutcome {
    UpdateAvailable(ReleaseUpdateInfo),
    UpToDate { latest_tag: String },
    Failed(String),
}

/// Global state for background update checking and the in-game update confirmation modal.
#[derive(Resource, Default)]
pub struct UpdateCheckState {
    receiver: Option<Mutex<mpsc::Receiver<UpdateCheckOutcome>>>,
    pub available_update: Option<ReleaseUpdateInfo>,
    pub prompt_visible: bool,
    pub dismissed: bool,
    pub just_dismissed: bool,
    pub status_message: Option<String>,
    pub is_launching_updater: bool,
}

/// Parses a `vX.Y.Z` or `X.Y.Z` (ignoring optional `-prerelease` / `+build` suffix) version tuple.
pub fn parse_semver_tuple(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// Returns `true` iff `latest` is strictly newer than `current` under semantic versioning.
pub fn is_newer_version(current: &str, latest: &str) -> bool {
    match (parse_semver_tuple(current), parse_semver_tuple(latest)) {
        (Some(cur), Some(lat)) => lat > cur,
        _ => false,
    }
}

/// Minimal zero-dependency extractor for a top-level string field in GitHub Releases JSON.
pub fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let mut search_from = 0;

    while let Some(rel_idx) = json[search_from..].find(&needle) {
        let after_key = search_from + rel_idx + needle.len();
        let rest = &json[after_key..];
        let mut chars = rest.char_indices().peekable();

        // Skip whitespace before ':'
        while let Some(&(_, c)) = chars.peek() {
            if c.is_ascii_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        if chars.next().map(|(_, c)| c) != Some(':') {
            search_from = after_key;
            continue;
        }
        // Skip whitespace after ':'
        while let Some(&(_, c)) = chars.peek() {
            if c.is_ascii_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        if chars.next().map(|(_, c)| c) != Some('"') {
            search_from = after_key;
            continue;
        }

        let mut value = String::new();
        let mut escaped = false;
        for (_, c) in chars {
            if escaped {
                match c {
                    'n' => value.push('\n'),
                    'r' => value.push('\r'),
                    't' => value.push('\t'),
                    '"' => value.push('"'),
                    '\\' => value.push('\\'),
                    '/' => value.push('/'),
                    other => value.push(other),
                }
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                return Some(value);
            } else {
                value.push(c);
            }
        }
        return None;
    }

    None
}

/// Decides whether the startup background update check should run.
/// - Standalone release executables check by default unless `SPACE_CHECK_UPDATE=0|off|false|none`.
/// - `cargo run` / `./run.sh` dev builds skip checking unless `SPACE_CHECK_UPDATE=1|on|true`
///   or `SPACE_MOCK_UPDATE=<version>` is explicitly set.
pub fn should_run_update_check(
    env_check: Option<&str>,
    env_mock: Option<&str>,
    is_cargo_run: bool,
) -> bool {
    if env_mock.map(|s| !s.trim().is_empty()).unwrap_or(false) {
        return true;
    }
    if let Some(raw) = env_check {
        let v = raw.trim();
        if v.eq_ignore_ascii_case("0")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("none")
        {
            return false;
        }
        if v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
        {
            return true;
        }
    }
    !is_cargo_run
}

/// Locates the bundled standalone updater script next to the running executable.
/// In dev/testing mode, `SPACE_MOCK_UPDATER=<path>` can explicitly supply a script path to preview
/// the `[ UPDATE NOW ]` button without moving files into `CARGO_TARGET_DIR`.
pub fn locate_bundled_updater_script(exe_dir: &Path) -> Option<PathBuf> {
    if let Ok(override_path) = std::env::var("SPACE_MOCK_UPDATER") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    #[cfg(windows)]
    {
        for candidate in ["update.ps1", "update.bat"] {
            let path = exe_dir.join(candidate);
            if path.is_file() {
                return Some(path);
            }
        }
        None
    }
    #[cfg(not(windows))]
    {
        let path = exe_dir.join("update.sh");
        if path.is_file() {
            Some(path)
        } else {
            None
        }
    }
}

/// Copies `text` to the OS clipboard across Wayland (`wl-copy`), X11 (`xclip`/`xsel`),
/// and Windows (`clip.exe` / PowerShell `Set-Clipboard`) without extra crate dependencies.
pub fn copy_text_to_clipboard(text: &str) -> Result<(), String> {
    fn pipe_to_command(
        program: &str,
        args: &[&str],
        text: &str,
        #[cfg(windows)] hide_window: bool,
    ) -> bool {
        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(windows)]
        if hide_window {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let Ok(mut child) = cmd.spawn() else {
            return false;
        };
        if let Some(mut stdin) = child.stdin.take() {
            if stdin.write_all(text.as_bytes()).is_err() {
                let _ = child.wait();
                return false;
            }
        }
        child.wait().map(|s| s.success()).unwrap_or(false)
    }

    #[cfg(windows)]
    {
        if pipe_to_command("clip.exe", &[], text, true) {
            return Ok(());
        }
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let escaped = text.replace('\'', "''");
        let ps = format!("Set-Clipboard -Value '{}'", escaped);
        if Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-Command",
                &ps,
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return Ok(());
        }
        Err("Windows clipboard tool (clip.exe / Set-Clipboard) unavailable".to_string())
    }

    #[cfg(not(windows))]
    {
        let on_wayland = std::env::var_os("WAYLAND_DISPLAY")
            .map(|v| !v.is_empty())
            .unwrap_or(false);

        if on_wayland && pipe_to_command("wl-copy", &[], text) {
            return Ok(());
        }
        if pipe_to_command("xclip", &["-selection", "clipboard"], text) {
            return Ok(());
        }
        if pipe_to_command("xsel", &["--clipboard", "--input"], text) {
            return Ok(());
        }
        if !on_wayland && pipe_to_command("wl-copy", &[], text) {
            return Ok(());
        }

        Err("Install 'wl-clipboard' (Wayland) or 'xclip'/'xsel' (X11) to copy to clipboard".to_string())
    }
}

#[cfg(not(windows))]
fn fetch_latest_release_json() -> Result<String, String> {
    match Command::new("curl")
        .args([
            "-fsSL",
            "--max-time",
            "5",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: Space-Explorer",
            RELEASES_API_URL,
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        Ok(output) if output.status.success() => {
            return String::from_utf8(output.stdout)
                .map_err(|_| "invalid UTF-8 response from GitHub API".to_string());
        }
        Ok(output) => {
            // Fall through to wget in case curl failed due to missing certs/proxy setup
            let curl_code = output.status.code().unwrap_or(-1);
            if let Ok(wout) = Command::new("wget")
                .args([
                    "-qO-",
                    "-T",
                    "5",
                    "--header=Accept: application/vnd.github+json",
                    "--header=User-Agent: Space-Explorer",
                    RELEASES_API_URL,
                ])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
            {
                if wout.status.success() {
                    return String::from_utf8(wout.stdout)
                        .map_err(|_| "invalid UTF-8 response from GitHub API".to_string());
                }
            }
            return Err(format!("curl exited with status {}", curl_code));
        }
        Err(_) => {}
    }

    match Command::new("wget")
        .args([
            "-qO-",
            "-T",
            "5",
            "--header=Accept: application/vnd.github+json",
            "--header=User-Agent: Space-Explorer",
            RELEASES_API_URL,
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        Ok(output) if output.status.success() => String::from_utf8(output.stdout)
            .map_err(|_| "invalid UTF-8 response from GitHub API".to_string()),
        Ok(output) => Err(format!(
            "wget exited with status {}",
            output.status.code().unwrap_or(-1)
        )),
        Err(_) => Err("neither 'curl' nor 'wget' was found".to_string()),
    }
}

#[cfg(windows)]
fn fetch_latest_release_json() -> Result<String, String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    if let Ok(output) = Command::new("curl.exe")
        .args([
            "-fsSL",
            "--max-time",
            "5",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: Space-Explorer",
            RELEASES_API_URL,
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        if output.status.success() {
            return String::from_utf8(output.stdout)
                .map_err(|_| "invalid UTF-8 response from GitHub API".to_string());
        }
    }

    let ps_cmd = format!(
        "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; \
         (Invoke-WebRequest -Uri '{}' -Headers @{{'Accept'='application/vnd.github+json';'User-Agent'='Space-Explorer'}} -TimeoutSec 5 -UseBasicParsing).Content",
        RELEASES_API_URL
    );
    match Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-Command",
            &ps_cmd,
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        Ok(output) if output.status.success() => String::from_utf8(output.stdout)
            .map_err(|_| "invalid UTF-8 response from GitHub API".to_string()),
        Ok(output) => Err(format!(
            "HTTP request failed (exit code {})",
            output.status.code().unwrap_or(-1)
        )),
        Err(_) => Err("neither curl.exe nor powershell.exe could fetch release metadata".to_string()),
    }
}

fn check_for_update_blocking(exe_dir: Option<PathBuf>) -> UpdateCheckOutcome {
    // Local dev/UI testing hook: SPACE_MOCK_UPDATE=0.9.9 forces a mock update prompt
    if let Ok(mock_raw) = std::env::var("SPACE_MOCK_UPDATE") {
        let trimmed = mock_raw.trim();
        if !trimmed.is_empty() {
            let clean = trimmed.trim_start_matches(['v', 'V']).to_string();
            let tag_name = format!("v{}", clean);
            if is_newer_version(CURRENT_VERSION, trimmed) {
                let updater_script_path = exe_dir.as_deref().and_then(locate_bundled_updater_script);
                return UpdateCheckOutcome::UpdateAvailable(ReleaseUpdateInfo {
                    current_version: CURRENT_VERSION.to_string(),
                    latest_version: clean,
                    tag_name,
                    release_url: RELEASES_PAGE_URL.to_string(),
                    updater_script_path,
                });
            }
            return UpdateCheckOutcome::UpToDate {
                latest_tag: format!("{} (SPACE_MOCK_UPDATE)", tag_name),
            };
        }
    }

    let json = match fetch_latest_release_json() {
        Ok(j) => j,
        Err(err) => return UpdateCheckOutcome::Failed(err),
    };

    let Some(tag_name) = extract_json_string_field(&json, "tag_name") else {
        return UpdateCheckOutcome::Failed("missing 'tag_name' in GitHub release JSON".to_string());
    };

    if !is_newer_version(CURRENT_VERSION, &tag_name) {
        return UpdateCheckOutcome::UpToDate {
            latest_tag: tag_name,
        };
    }

    let latest_version = tag_name.trim().trim_start_matches(['v', 'V']).to_string();
    let release_url = extract_json_string_field(&json, "html_url")
        .filter(|u| u.starts_with("https://"))
        .unwrap_or_else(|| RELEASES_PAGE_URL.to_string());
    let updater_script_path = exe_dir.as_deref().and_then(locate_bundled_updater_script);

    UpdateCheckOutcome::UpdateAvailable(ReleaseUpdateInfo {
        current_version: CURRENT_VERSION.to_string(),
        latest_version,
        tag_name,
        release_url,
        updater_script_path,
    })
}

/// Spawns the bundled updater script in a detached process that waits for `pid` to exit,
/// downloads & verifies the latest release, swaps files atomically, and relaunches the game.
pub fn spawn_detached_updater(script_path: &Path, pid: u32) -> Result<(), String> {
    if !script_path.is_file() {
        return Err(format!(
            "Updater script not found at '{}'",
            script_path.display()
        ));
    }
    let work_dir = script_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let pid_str = pid.to_string();

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;

        let is_ps1 = script_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("ps1"))
            .unwrap_or(false);

        let mut cmd = if is_ps1 {
            let mut c = Command::new("powershell.exe");
            c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
                .arg(script_path)
                .args(["-WaitPid", &pid_str, "-Relaunch", "-PauseOnError", "-Yes"]);
            c
        } else {
            let mut c = Command::new("cmd.exe");
            c.arg("/C")
                .arg(script_path)
                .args(["-WaitPid", &pid_str, "-Relaunch", "-Yes"]);
            c
        };

        cmd.current_dir(&work_dir)
            .creation_flags(CREATE_NEW_CONSOLE)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("Failed to launch Windows updater: {}", e))
    }

    #[cfg(not(windows))]
    {
        // Prefer launching inside a visible terminal emulator so the user sees download & SHA-256 progress
        let script_str = script_path.to_string_lossy().into_owned();
        let terminals: &[(&str, &[&str])] = &[
            ("konsole", &["-e"]),
            ("gnome-terminal", &["--"]),
            ("kitty", &[]),
            ("alacritty", &["-e"]),
            ("xfce4-terminal", &["-x"]),
            ("foot", &[]),
            ("wezterm", &["start", "--"]),
            ("x-terminal-emulator", &["-e"]),
            ("xterm", &["-e"]),
        ];

        for &(term, prefix) in terminals {
            let mut cmd = Command::new(term);
            cmd.current_dir(&work_dir)
                .args(prefix)
                .args([
                    "bash",
                    &script_str,
                    "--wait-pid",
                    &pid_str,
                    "--relaunch",
                    "--pause-on-error",
                    "--yes",
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());

            if cmd.spawn().is_ok() {
                return Ok(());
            }
        }

        // Headless/minimal desktop fallback: run bash updater detached and log to space_explorer_update.log
        let log_path = work_dir.join("space_explorer_update.log");
        let stdout_cfg = std::fs::File::create(&log_path)
            .map(Stdio::from)
            .unwrap_or_else(|_| Stdio::null());
        let stderr_cfg = std::fs::OpenOptions::new()
            .append(true)
            .open(&log_path)
            .map(Stdio::from)
            .unwrap_or_else(|_| Stdio::null());

        Command::new("bash")
            .current_dir(&work_dir)
            .args([
                &script_str,
                "--wait-pid",
                &pid_str,
                "--relaunch",
                "--yes",
            ])
            .stdin(Stdio::null())
            .stdout(stdout_cfg)
            .stderr(stderr_cfg)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("Failed to launch Linux updater: {}", e))
    }
}

/// Startup system: kicks off a single non-blocking background thread to check GitHub Releases.
pub fn start_background_update_check_system(
    mut state: ResMut<UpdateCheckState>,
    self_test: Option<Res<crate::self_test::SelfTestConfig>>,
) {
    if self_test.as_ref().map_or(false, |s| s.enabled) {
        return;
    }
    let env_check = std::env::var("SPACE_CHECK_UPDATE").ok();
    let env_mock = std::env::var("SPACE_MOCK_UPDATE").ok();
    let is_cargo_run = std::env::var_os("CARGO_MANIFEST_DIR").is_some();

    if !should_run_update_check(env_check.as_deref(), env_mock.as_deref(), is_cargo_run) {
        if is_cargo_run && env_check.is_none() {
            info!(
                "Update check: skipped in dev/cargo run (v{}; set SPACE_CHECK_UPDATE=1 to query GitHub or SPACE_MOCK_UPDATE=X.Y.Z to preview).",
                CURRENT_VERSION
            );
        } else {
            info!("Update check: disabled via SPACE_CHECK_UPDATE.");
        }
        return;
    }

    if let Some(ref mock) = env_mock {
        if !mock.trim().is_empty() {
            info!(
                "Update check: testing with SPACE_MOCK_UPDATE={} (installed v{}).",
                mock.trim(),
                CURRENT_VERSION
            );
        }
    } else {
        info!(
            "Update check: querying GitHub Releases ({}) for updates to v{}...",
            GITHUB_REPO, CURRENT_VERSION
        );
    }

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));

    let (tx, rx) = mpsc::channel();
    state.receiver = Some(Mutex::new(rx));

    let _ = std::thread::Builder::new()
        .name("space-update-check".to_string())
        .spawn(move || {
            let result = check_for_update_blocking(exe_dir);
            let _ = tx.send(result);
        });
}

/// Update system: polls the one-shot background thread and displays the confirmation modal
/// once the startup loading screen has faded out.
pub fn poll_update_check_system(
    mut state: ResMut<UpdateCheckState>,
    loading_tracker: Option<Res<crate::ui::StartupLoadingTracker>>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
) {
    // 1. Poll background check channel once (zero cost after result arrives)
    let mut channel_finished = false;
    let mut received_outcome: Option<UpdateCheckOutcome> = None;
    if let Some(ref rx_mutex) = state.receiver {
        if let Ok(rx) = rx_mutex.lock() {
            match rx.try_recv() {
                Ok(outcome) => {
                    received_outcome = Some(outcome);
                    channel_finished = true;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    channel_finished = true;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    if channel_finished {
        state.receiver = None;
        match received_outcome {
            Some(UpdateCheckOutcome::UpdateAvailable(info)) => {
                info!(
                    "Update check: newer release available on {} (v{} -> v{}, updater script: {}).",
                    GITHUB_REPO,
                    info.current_version,
                    info.latest_version,
                    info.updater_script_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "not found next to executable".to_string())
                );
                state.available_update = Some(info);
            }
            Some(UpdateCheckOutcome::UpToDate { latest_tag }) => {
                info!(
                    "Update check: up to date (installed v{}, latest GitHub release {}).",
                    CURRENT_VERSION, latest_tag
                );
            }
            Some(UpdateCheckOutcome::Failed(reason)) => {
                warn!(
                    "Update check: could not query GitHub Releases ({}); continuing offline.",
                    reason
                );
            }
            None => {}
        }
    }

    // 2. Show confirmation panel automatically once the startup loading screen has cleared
    if state.available_update.is_some() && !state.prompt_visible && !state.dismissed {
        let loading_done = loading_tracker
            .as_ref()
            .map_or(true, |t| t.is_loaded && t.opacity <= 0.05);
        if loading_done {
            state.prompt_visible = true;
            if let Ok(mut window) = windows.get_single_mut() {
                window.cursor_options.grab_mode = CursorGrabMode::None;
                window.cursor_options.visible = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semver_parsing_and_comparison() {
        assert_eq!(parse_semver_tuple("0.7.1"), Some((0, 7, 1)));
        assert_eq!(parse_semver_tuple("v0.7.2"), Some((0, 7, 2)));
        assert_eq!(parse_semver_tuple("V1.10.3-beta.1"), Some((1, 10, 3)));
        assert_eq!(parse_semver_tuple("invalid"), None);

        assert!(is_newer_version("0.7.1", "v0.7.2"));
        assert!(is_newer_version("0.7.2", "v0.7.10"));
        assert!(is_newer_version("0.7.9", "v0.8.0"));
        assert!(!is_newer_version("0.7.1", "v0.7.1"));
        assert!(!is_newer_version("0.7.2", "v0.7.1"));
    }

    #[test]
    fn test_extract_json_string_field_github_release() {
        let sample = r#"{
            "url": "https://api.github.com/repos/LarmeedLS/Space-Explorer/releases/1",
            "html_url": "https://github.com/LarmeedLS/Space-Explorer/releases/tag/v0.7.2",
            "tag_name": "v0.7.2",
            "name": "Space-Explorer \"v0.7.2\""
        }"#;
        assert_eq!(
            extract_json_string_field(sample, "tag_name").as_deref(),
            Some("v0.7.2")
        );
        assert_eq!(
            extract_json_string_field(sample, "html_url").as_deref(),
            Some("https://github.com/LarmeedLS/Space-Explorer/releases/tag/v0.7.2")
        );
        assert_eq!(
            extract_json_string_field(sample, "name").as_deref(),
            Some("Space-Explorer \"v0.7.2\"")
        );
        assert_eq!(extract_json_string_field(sample, "missing"), None);
    }

    #[test]
    fn test_should_run_update_check_defaults_and_overrides() {
        // Standalone release binary checks by default
        assert!(should_run_update_check(None, None, false));
        // Dev `cargo run` skips by default
        assert!(!should_run_update_check(None, None, true));
        // Explicit disable blocks even standalone
        assert!(!should_run_update_check(Some("off"), None, false));
        assert!(!should_run_update_check(Some("0"), None, false));
        // Explicit enable works even in dev
        assert!(should_run_update_check(Some("1"), None, true));
        // Mock update always enables the check path
        assert!(should_run_update_check(Some("0"), Some("9.9.9"), true));
    }
}
