#!/usr/bin/env bash
# ==============================================================================
# Space-Explorer: Portable Linux Auto-Updater
# Downloads the latest GitHub Release (.7z), verifies SHA256.txt when published,
# extracts to a same-filesystem staging directory, and atomically swaps files
# in-place with automatic rollback on failure.
# ==============================================================================
set -euo pipefail

GITHUB_REPO="LarmeedLS/Space-Explorer"
API_URL="https://api.github.com/repos/${GITHUB_REPO}/releases/latest"

# ANSI Colors (disabled when stdout is not a TTY)
if [ -t 1 ]; then
    BOLD='\033[1m'
    RED='\033[0;31m'
    GREEN='\033[0;32m'
    YELLOW='\033[1;33m'
    BLUE='\033[0;34m'
    CYAN='\033[0;36m'
    RESET='\033[0m'
else
    BOLD='' RED='' GREEN='' YELLOW='' BLUE='' CYAN='' RESET=''
fi

log_info()    { echo -e "${BLUE}${BOLD}[INFO]${RESET} $1"; }
log_success() { echo -e "${GREEN}${BOLD}[OK]${RESET} $1"; }
log_warn()    { echo -e "${YELLOW}${BOLD}[WARN]${RESET} $1"; }
log_error()   { echo -e "${RED}${BOLD}[ERROR]${RESET} $1" >&2; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${SCRIPT_DIR}"

CHECK_ONLY="false"
FORCE_UPDATE="false"
SKIP_VERIFY="false"
RELAUNCH="false"
PAUSE_ON_ERROR="false"
WAIT_PID=""

print_help() {
    echo -e "${BOLD}Space-Explorer Linux Auto-Updater${RESET}"
    echo ""
    echo -e "${BOLD}Usage:${RESET} $(basename "$0") [OPTIONS]"
    echo ""
    echo -e "${BOLD}Options:${RESET}"
    echo "  --check            Check if a newer release is available without modifying files"
    echo "  --force            Download and reinstall even if already on the latest version"
    echo "  --skip-verify      Skip SHA256.txt verification (not recommended)"
    echo "  --wait-pid <PID>   Wait for running game PID to exit before updating"
    echo "  --relaunch         Relaunch Space-Explorer after a successful update"
    echo "  --pause-on-error   Wait for Enter before closing if an error occurs"
    echo "  -y, --yes          Run non-interactively (accepted for game handoff)"
    echo "  -h, --help         Show this help message"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --check)
            CHECK_ONLY="true"
            shift
            ;;
        --force)
            FORCE_UPDATE="true"
            shift
            ;;
        --skip-verify)
            SKIP_VERIFY="true"
            shift
            ;;
        --relaunch)
            RELAUNCH="true"
            shift
            ;;
        --pause-on-error)
            PAUSE_ON_ERROR="true"
            shift
            ;;
        -y|--yes)
            shift
            ;;
        --wait-pid)
            if [ $# -lt 2 ]; then
                log_error "--wait-pid requires a PID argument."
                exit 1
            fi
            WAIT_PID="$2"
            shift 2
            ;;
        --wait-pid=*)
            WAIT_PID="${1#*=}"
            shift
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            print_help
            exit 1
            ;;
    esac
done

# Guard against accidentally running inside the Git source repository
if [ -f "${INSTALL_DIR}/Cargo.toml" ] && [ -f "${INSTALL_DIR}/src/main.rs" ]; then
    log_error "This updater is meant for portable release folders, not the Git source repository."
    log_info "To update a source checkout, run 'git pull' and rebuild with './run.sh'."
    exit 1
fi
if [ "$(basename "${INSTALL_DIR}")" = "tools" ] && [ -f "${INSTALL_DIR}/../Cargo.toml" ] && [ -f "${INSTALL_DIR}/../src/main.rs" ]; then
    log_error "This updater is meant for portable release folders, not 'tools/' inside the Git source repository."
    log_info "To update a source checkout, run 'git pull' and rebuild with './run.sh'."
    exit 1
fi

normalize_version() {
    printf '%s' "$1" | tr -d '\r\n ' | sed -E 's/^[vV]//'
}

read_installed_version() {
    if [ -f "${INSTALL_DIR}/VERSION.txt" ]; then
        normalize_version "$(head -n 1 "${INSTALL_DIR}/VERSION.txt")"
    else
        printf '%s' "unknown"
    fi
}

detect_downloader() {
    if command -v curl >/dev/null 2>&1; then
        DOWNLOADER="curl"
    elif command -v wget >/dev/null 2>&1; then
        DOWNLOADER="wget"
    else
        log_error "Neither 'curl' nor 'wget' was found. Please install curl to use the updater."
        exit 1
    fi
}

detect_extractor() {
    if command -v 7zz >/dev/null 2>&1; then
        EXTRACTOR="7zz"
        EXTRACTOR_KIND="7z"
    elif command -v 7z >/dev/null 2>&1; then
        EXTRACTOR="7z"
        EXTRACTOR_KIND="7z"
    elif command -v 7za >/dev/null 2>&1; then
        EXTRACTOR="7za"
        EXTRACTOR_KIND="7z"
    elif command -v bsdtar >/dev/null 2>&1; then
        EXTRACTOR="bsdtar"
        EXTRACTOR_KIND="bsdtar"
    elif command -v tar >/dev/null 2>&1 && tar --version 2>/dev/null | grep -qiE 'bsdtar|libarchive'; then
        EXTRACTOR="tar"
        EXTRACTOR_KIND="bsdtar"
    else
        log_error "No .7z extractor found on this system (GNU tar does not natively support .7z)."
        echo ""
        echo "Please install one of the following packages and re-run $(basename "$0"):"
        echo "  Arch / CachyOS:  sudo pacman -Syu 7zip"
        echo "  Debian / Ubuntu: sudo apt install p7zip-full"
        echo "  Fedora:          sudo dnf install 7zip-standalone-all   (or p7zip-plugins)"
        echo "  Any distro:      libarchive (provides bsdtar)"
        exit 1
    fi
}

fetch_text() {
    local url="$1"
    if [ "${DOWNLOADER}" = "curl" ]; then
        curl -fsSL \
            -H "Accept: application/vnd.github+json" \
            -H "User-Agent: Space-Explorer-Updater" \
            "${url}"
    else
        wget -qO- \
            --header="Accept: application/vnd.github+json" \
            --header="User-Agent: Space-Explorer-Updater" \
            "${url}"
    fi
}

download_file() {
    local url="$1"
    local dest="$2"
    if [ "${DOWNLOADER}" = "curl" ]; then
        curl -fL --progress-bar \
            -H "User-Agent: Space-Explorer-Updater" \
            -o "${dest}" "${url}"
    else
        wget --show-progress \
            --header="User-Agent: Space-Explorer-Updater" \
            -O "${dest}" "${url}"
    fi
}

compute_sha256() {
    local file_path="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${file_path}" | awk '{print tolower($1)}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "${file_path}" | awk '{print tolower($1)}'
    else
        log_error "Neither 'sha256sum' nor 'shasum' is available to verify SHA256.txt."
        exit 1
    fi
}

# Parse tag_name, Linux .7z asset name/URL, and optional SHA256.txt URL from GitHub JSON
parse_release_json() {
    local json_file="$1"
    if command -v jq >/dev/null 2>&1; then
        TAG_NAME="$(jq -r '.tag_name // empty' "${json_file}")"
        ASSET_NAME="$(jq -r '.assets[] | select(.name | test("^Space-Explorer-Linux-.*\\.7z$")) | .name' "${json_file}" | head -n 1)"
        ASSET_URL="$(jq -r '.assets[] | select(.name | test("^Space-Explorer-Linux-.*\\.7z$")) | .browser_download_url' "${json_file}" | head -n 1)"
        SHA_URL="$(jq -r '.assets[] | select(.name == "SHA256.txt") | .browser_download_url' "${json_file}" | head -n 1)"
    elif command -v python3 >/dev/null 2>&1; then
        local parsed
        parsed="$(python3 - "${json_file}" <<'PY'
import json, re, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
tag = data.get("tag_name") or ""
asset_name = ""
asset_url = ""
sha_url = ""
for asset in data.get("assets", []):
    name = asset.get("name", "")
    url = asset.get("browser_download_url", "")
    if not asset_name and re.match(r"^Space-Explorer-Linux-.*\.7z$", name):
        asset_name = name
        asset_url = url
    elif name == "SHA256.txt" and not sha_url:
        sha_url = url
print(tag)
print(asset_name)
print(asset_url)
print(sha_url)
PY
)"
        TAG_NAME="$(printf '%s\n' "${parsed}" | sed -n '1p')"
        ASSET_NAME="$(printf '%s\n' "${parsed}" | sed -n '2p')"
        ASSET_URL="$(printf '%s\n' "${parsed}" | sed -n '3p')"
        SHA_URL="$(printf '%s\n' "${parsed}" | sed -n '4p')"
    else
        # Pure POSIX fallback (handles both pretty-printed and compact JSON)
        TAG_NAME="$(grep -oE '"tag_name"[[:space:]]*:[[:space:]]*"[^"]+"' "${json_file}" | head -n 1 | sed -E 's/.*"([^"]+)"$/\1/' || true)"
        ASSET_URL="$(grep -oE '"browser_download_url"[[:space:]]*:[[:space:]]*"https://[^"]*Space-Explorer-Linux-[^"]*\.7z"' "${json_file}" | head -n 1 | sed -E 's/.*"([^"]+)"$/\1/' || true)"
        ASSET_NAME="$(basename "${ASSET_URL:-}")"
        SHA_URL="$(grep -oE '"browser_download_url"[[:space:]]*:[[:space:]]*"https://[^"]*/SHA256\.txt"' "${json_file}" | head -n 1 | sed -E 's/.*"([^"]+)"$/\1/' || true)"
    fi
}

STAGING_DIR=""
BACKUP_DIR=""
SWAPPED_ITEMS=()
SWAP_IN_PROGRESS="false"

rollback_swap() {
    if [ "${SWAP_IN_PROGRESS}" != "true" ]; then
        return
    fi
    log_warn "Update failed during file swap — rolling back to previous installation..."
    local i item
    for (( i=${#SWAPPED_ITEMS[@]}-1; i>=0; i-- )); do
        item="${SWAPPED_ITEMS[i]}"
        rm -rf "${INSTALL_DIR:?}/${item}"
        if [ -e "${BACKUP_DIR}/${item}" ]; then
            mv "${BACKUP_DIR}/${item}" "${INSTALL_DIR}/${item}"
        fi
    done
    SWAP_IN_PROGRESS="false"
    log_warn "Rollback complete. Previous installation has been restored."
}

cleanup() {
    local exit_code=$?
    if [ "${exit_code}" -ne 0 ]; then
        rollback_swap || true
    fi
    if [ -n "${STAGING_DIR}" ] && [ -d "${STAGING_DIR}" ]; then
        rm -rf "${STAGING_DIR}"
    fi
    if [ "${exit_code}" -ne 0 ] && [ "${PAUSE_ON_ERROR}" = "true" ] && [ -t 0 ]; then
        echo ""
        read -rp "Update failed. Press Enter to close..." _ || true
    fi
}
trap cleanup EXIT

pid_is_running() {
    local pid="$1"
    if ! kill -0 "${pid}" 2>/dev/null; then
        return 1
    fi
    # On Linux, an exited zombie (State: Z/X) still succeeds on kill -0 until reaped
    if [ -r "/proc/${pid}/status" ]; then
        local state
        state="$(awk '/^State:/ {print $2; exit}' "/proc/${pid}/status" 2>/dev/null || true)"
        if [ "${state}" = "Z" ] || [ "${state}" = "X" ]; then
            return 1
        fi
    fi
    return 0
}

wait_for_game_exit() {
    if [ -z "${WAIT_PID}" ]; then
        return 0
    fi
    if ! printf '%s' "${WAIT_PID}" | grep -qE '^[0-9]+$'; then
        return 0
    fi
    if pid_is_running "${WAIT_PID}"; then
        log_info "Waiting for Space-Explorer (PID ${WAIT_PID}) to close..."
        local waited=0
        while pid_is_running "${WAIT_PID}" && [ "${waited}" -lt 75 ]; do
            sleep 0.2
            waited=$((waited + 1))
        done
        if pid_is_running "${WAIT_PID}"; then
            log_error "Space-Explorer (PID ${WAIT_PID}) did not exit in time. Please close it and retry."
            exit 1
        fi
    fi
}

atomic_swap_entry() {
    local name="$1"
    local src="${PAYLOAD_DIR}/${name}"
    local dst="${INSTALL_DIR}/${name}"

    if [ ! -e "${src}" ]; then
        return 0
    fi

    if [ -e "${dst}" ]; then
        mv "${dst}" "${BACKUP_DIR}/${name}"
    fi
    mv "${src}" "${dst}"
    SWAPPED_ITEMS+=("${name}")
}

main() {
    echo -e "${CYAN}${BOLD}Space-Explorer Auto-Updater (Linux)${RESET}"
    echo ""

    detect_downloader
    if [ "${CHECK_ONLY}" != "true" ]; then
        detect_extractor
    fi

    local installed_ver
    installed_ver="$(read_installed_version)"
    log_info "Install directory: ${INSTALL_DIR}"
    log_info "Installed version: ${BOLD}${installed_ver}${RESET}"

    if [ ! -w "${INSTALL_DIR}" ]; then
        log_error "Install directory is not writable: ${INSTALL_DIR}"
        exit 1
    fi

    # Create staging directory on the SAME filesystem for true atomic mv (rename(2))
    STAGING_DIR="$(mktemp -d "${INSTALL_DIR}/.update-staging.XXXXXX")"
    BACKUP_DIR="${STAGING_DIR}/backup"
    mkdir -p "${BACKUP_DIR}"

    log_info "Checking latest release from GitHub (${GITHUB_REPO})..."
    local release_json="${STAGING_DIR}/release.json"
    if ! fetch_text "${API_URL}" > "${release_json}"; then
        log_error "Failed to contact GitHub Releases API (${API_URL})."
        exit 1
    fi

    TAG_NAME=""
    ASSET_NAME=""
    ASSET_URL=""
    SHA_URL=""
    parse_release_json "${release_json}"

    if [ -z "${TAG_NAME}" ] || [ -z "${ASSET_URL}" ] || [ -z "${ASSET_NAME}" ]; then
        log_error "Could not locate a Space-Explorer Linux (.7z) asset in the latest GitHub release."
        exit 1
    fi

    local latest_ver
    latest_ver="$(normalize_version "${TAG_NAME}")"
    log_info "Latest release:    ${BOLD}v${latest_ver}${RESET} (${ASSET_NAME})"

    if [ "${installed_ver}" = "${latest_ver}" ] && [ "${FORCE_UPDATE}" != "true" ]; then
        log_success "Space-Explorer is already up to date (v${installed_ver})."
        exit 0
    fi

    if [ "${CHECK_ONLY}" = "true" ]; then
        log_info "Update available: ${installed_ver} -> v${latest_ver}"
        log_info "Run '$(basename "$0")' without --check to install it."
        exit 0
    fi

    # Wait for the calling game process to exit cleanly when handed off from in-game UI
    wait_for_game_exit

    # Refuse to overwrite while Space-Explorer is running from this directory
    if command -v pgrep >/dev/null 2>&1; then
        if pgrep -f "${INSTALL_DIR}/space_explorer" >/dev/null 2>&1; then
            log_error "Space-Explorer appears to be running from '${INSTALL_DIR}'."
            log_info "Please close the game and run '$(basename "$0")' again."
            exit 1
        fi
    fi

    log_info "Using archive extractor: ${EXTRACTOR}"
    local archive_path="${STAGING_DIR}/${ASSET_NAME}"
    log_info "Downloading ${ASSET_NAME}..."
    download_file "${ASSET_URL}" "${archive_path}"

    # Verify SHA256.txt when present in the release
    if [ "${SKIP_VERIFY}" = "true" ]; then
        log_warn "Skipping SHA-256 verification (--skip-verify)."
    elif [ -n "${SHA_URL}" ]; then
        log_info "Downloading SHA256.txt and verifying archive integrity..."
        local sha_file="${STAGING_DIR}/SHA256.txt"
        download_file "${SHA_URL}" "${sha_file}"

        local expected_hash
        expected_hash="$(
            tr -d '\r' < "${sha_file}" \
            | awk -v target="${ASSET_NAME}" '
                {
                    name = $2
                    sub(/^\*/, "", name)
                    sub(/^.*\//, "", name)
                    if (name == target) {
                        print tolower($1)
                        exit
                    }
                }
            '
        )"

        if [ -z "${expected_hash}" ]; then
            log_error "SHA256.txt did not contain an entry for '${ASSET_NAME}'."
            exit 1
        fi

        local actual_hash
        actual_hash="$(compute_sha256 "${archive_path}")"
        if [ "${actual_hash}" != "${expected_hash}" ]; then
            log_error "SHA-256 checksum mismatch for ${ASSET_NAME}!"
            log_error "  Expected: ${expected_hash}"
            log_error "  Actual:   ${actual_hash}"
            exit 1
        fi
        log_success "SHA-256 verified (${actual_hash:0:16}...)."
    else
        log_warn "SHA256.txt is not attached to release ${TAG_NAME}; skipping checksum verification."
    fi

    # Extract archive into staging directory BEFORE touching live installation
    local extract_dir="${STAGING_DIR}/extracted"
    mkdir -p "${extract_dir}"
    log_info "Extracting archive to staging directory..."
    if [ "${EXTRACTOR_KIND}" = "7z" ]; then
        "${EXTRACTOR}" x -y "-o${extract_dir}" "${archive_path}" >/dev/null
    else
        "${EXTRACTOR}" -xf "${archive_path}" -C "${extract_dir}"
    fi

    if [ -d "${extract_dir}/Space-Explorer-Linux" ]; then
        PAYLOAD_DIR="${extract_dir}/Space-Explorer-Linux"
    else
        PAYLOAD_DIR="${extract_dir}"
    fi

    # Validate extracted payload before swapping anything
    if [ ! -f "${PAYLOAD_DIR}/space_explorer" ] || [ ! -d "${PAYLOAD_DIR}/assets" ]; then
        log_error "Extracted archive is missing expected 'space_explorer' binary or 'assets/' folder."
        exit 1
    fi

    chmod +x "${PAYLOAD_DIR}/space_explorer"
    [ -f "${PAYLOAD_DIR}/install_desktop.sh" ] && chmod +x "${PAYLOAD_DIR}/install_desktop.sh"
    [ -f "${PAYLOAD_DIR}/update.sh" ] && chmod +x "${PAYLOAD_DIR}/update.sh"
    if [ ! -f "${PAYLOAD_DIR}/VERSION.txt" ]; then
        printf '%s\n' "${latest_ver}" > "${PAYLOAD_DIR}/VERSION.txt"
    fi

    # Atomic in-place swap with automatic rollback on failure
    log_info "Applying update atomically..."
    SWAP_IN_PROGRESS="true"

    atomic_swap_entry "assets"
    atomic_swap_entry "space_explorer"
    atomic_swap_entry "install_desktop.sh"
    atomic_swap_entry "VERSION.txt"

    # Swap any other newly introduced top-level bundle files (except update.sh which goes last)
    local entry base
    for entry in "${PAYLOAD_DIR}"/*; do
        [ -e "${entry}" ] || continue
        base="$(basename "${entry}")"
        if [ "${base}" = "update.sh" ]; then
            continue
        fi
        atomic_swap_entry "${base}"
    done

    # Swap update.sh last (mv replaces the directory entry with a new inode safely)
    atomic_swap_entry "update.sh"

    SWAP_IN_PROGRESS="false"

    # Refresh Linux desktop entry/icon automatically if previously installed for this folder
    local desktop_file="${XDG_DATA_HOME:-${HOME}/.local/share}/applications/space-explorer.desktop"
    if [ -f "${desktop_file}" ] && [ -x "${INSTALL_DIR}/install_desktop.sh" ]; then
        if grep -Fq "${INSTALL_DIR}/space_explorer" "${desktop_file}" 2>/dev/null; then
            log_info "Refreshing desktop shortcut and icon..."
            "${INSTALL_DIR}/install_desktop.sh" >/dev/null 2>&1 || true
        fi
    fi

    echo ""
    log_success "Updated Space-Explorer: ${installed_ver} -> v${latest_ver}"

    if [ "${RELAUNCH}" = "true" ] && [ -x "${INSTALL_DIR}/space_explorer" ]; then
        log_info "Relaunching Space-Explorer..."
        (
            cd "${INSTALL_DIR}"
            nohup "${INSTALL_DIR}/space_explorer" >/dev/null 2>&1 </dev/null &
        )
    fi
}

main
