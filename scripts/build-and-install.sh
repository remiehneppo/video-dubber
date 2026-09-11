#!/usr/bin/env bash

set -Eeuo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dist_dir="${DIST_DIR:-${project_root}/dist}"
uv_bin="${UV_BIN:-uv}"
bin_dir="${1:-${UV_TOOL_BIN_DIR:-${HOME}/.local/bin}}"

if ! command -v "${uv_bin}" >/dev/null 2>&1; then
  echo "error: uv is required; install it before running this script" >&2
  exit 1
fi

mkdir -p "${dist_dir}" "${bin_dir}"

echo "Building video-dubber wheel..."
"${uv_bin}" build --wheel --out-dir "${dist_dir}" "${project_root}"

wheel_path="$({
  find "${dist_dir}" -maxdepth 1 -type f -name 'video_dubber-*.whl' -printf '%T@ %p\n'
} | sort -nr | head -n 1 | cut -d' ' -f2-)"

if [[ -z "${wheel_path}" || ! -f "${wheel_path}" ]]; then
  echo "error: build completed without a video-dubber wheel in ${dist_dir}" >&2
  exit 1
fi

echo "Installing ${wheel_path}..."
UV_TOOL_BIN_DIR="${bin_dir}" "${uv_bin}" tool install --force "${wheel_path}"

binary_path="${bin_dir}/dubber"
if [[ ! -x "${binary_path}" ]]; then
  echo "error: expected executable was not installed at ${binary_path}" >&2
  exit 1
fi

"${binary_path}" --help >/dev/null

case ":${PATH}:" in
  *":${bin_dir}:"*) ;;
  *) echo "warning: add ${bin_dir} to PATH to run dubber directly" >&2 ;;
esac

echo "Installed dubber at ${binary_path}"
