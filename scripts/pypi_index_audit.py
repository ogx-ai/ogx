#!/usr/bin/env python3
# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Audit the live PyPI index for stale or truncated package listings.

Background
----------
On 2026-11-27 and 2026-11-28 a transient PyPI index/CDN anomaly served
stale/truncated version listings for a small set of packages to some GitHub
runners. Unconstrained re-resolution (``ogx stack list-deps | xargs uv pip
install``) then selected the 2015-era versions the poisoned listings presented
as "latest available" (boto3 0.0.3, botocore 0.76.0, six 1.7.3, jmespath
0.5.0, plus bcdoc 0.12.2 via a real 2015 exact pin in boto3 0.0.3), silently
breaking CI.

This canary re-checks the index from a runner vantage point. For each anchor
package it compares the JSON API's latest version against the maximum version
present on the simple index page, and (for packages present in ``uv.lock``)
asserts that the locked version is still installable from the live index. Any
mismatch fails the job and the raw responses are preserved as artifacts.

Stdlib only; exits non-zero if any check fails.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Anchor packages: the poisoned set from the 2026-11 incident plus the other
# packages observed in the same windows. bcdoc is deliberately included even
# though it is not in our dependency graph: its appearance in resolutions was
# the fingerprint of the poisoning.
DEFAULT_PACKAGES = [
    "bcdoc",
    "boto3",
    "botocore",
    "elasticsearch",
    "google-genai",
    "httpx",
    "jmespath",
    "pydantic",
    "python-dateutil",
    "six",
    "websockets",
]

ARTIFACT_DIR = Path("pypi-audit-artifacts")
USER_AGENT = "ogx-pypi-index-audit/1.0"
TIMEOUT_S = 30

_FILE_REF_RE = re.compile(r'href="([^"]+)"')


_PRE_RELEASE_RE = re.compile(r"(^|[.\-_])(dev|alpha|beta|rc|a|b)[.\-_]?\d+$")


def is_prerelease(version: str) -> bool:
    """True for dev/alpha/beta/rc versions, which the API excludes from 'latest'."""
    return bool(_PRE_RELEASE_RE.search(version.lower()))


def version_key(version: str) -> tuple[int, ...]:
    """Minimal PEP 440 comparison key for ``N[.N...][.postN]`` versions.

    Sufficient for the audit set; unusual version forms (pre-releases, local
    labels) sort conservatively low rather than raising.
    """
    match = re.match(r"(\d+(?:\.\d+)*)(?:\.post(\d+))?", version.lower())
    if not match:
        return (0, 0, 0, 0, 0, 0, -1)
    nums = tuple(int(part) for part in match.group(1).split("."))
    post = int(match.group(2) or 0)
    padded = nums + (0, 0, 0, 0, 0, 0)
    return (*padded[:6], post)


def http_get(url: str) -> bytes:
    """GET an https URL with one retry; raises on the second failure."""
    if not url.startswith("https://pypi.org/"):
        raise ValueError(f"Refusing to fetch non-pypi.org URL: {url}")
    last_error: Exception | None = None
    for _attempt in (1, 2):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                data: bytes = response.read()
                return data
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
    raise RuntimeError(f"GET {url} failed after 2 attempts: {last_error}")


def parse_simple_page(html: str) -> dict[str, list[str]]:
    """Map normalized project name -> versions present on a simple index page."""
    found: dict[str, list[str]] = {}
    for raw in _FILE_REF_RE.findall(html):
        filename = raw.split("#", 1)[0].rsplit("/", 1)[-1]
        if filename.endswith(".whl"):
            parts = filename[:-4].split("-")
            if len(parts) < 2:
                continue
            name, version = parts[0], parts[1]
        elif filename.endswith(".tar.gz"):
            parts = filename[:-7].split("-")
            if len(parts) < 2:
                continue
            name, version = "-".join(parts[:-1]), parts[-1]
        else:
            continue
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        found.setdefault(normalized, []).append(version)
    return found


def fetch_api(package: str) -> dict[str, Any]:
    """Fetch the JSON API record; returns {latest, release_time_by_version}."""
    data = json.loads(http_get(f"https://pypi.org/pypi/{package}/json"))
    latest: str = data["info"]["version"]
    release_times: dict[str, str] = {}
    for version, files in data.get("releases", {}).items():
        if files:
            release_times[version] = files[0]["upload_time"][:10]
    return {"latest": latest, "release_times": release_times}


def load_lock_versions(lock_path: Path) -> dict[str, set[str]]:
    """name -> {versions} from uv.lock; empty dict if the lock is absent."""
    if not lock_path.exists():
        return {}
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    versions: dict[str, set[str]] = {}
    for package in data.get("package", []):
        version = package.get("version")
        if version:
            versions.setdefault(package["name"], set()).add(version)
    return versions


def audit_package(package: str, locked: set[str]) -> dict[str, Any]:
    """Run every index check for one package; collect failures, never raises."""
    result: dict[str, Any] = {"package": package, "failures": []}
    try:
        api = fetch_api(package)
    except Exception as error:
        result["failures"].append(f"JSON API fetch failed: {error}")
        return result

    result["api_latest"] = api["latest"]
    result["release_time_api_latest"] = api["release_times"].get(api["latest"], "unknown")
    try:
        html = http_get(f"https://pypi.org/simple/{package}/").decode("utf-8", "replace")
        (ARTIFACT_DIR / f"{package}.simple.html").write_text(html, encoding="utf-8")
    except Exception as error:
        result["failures"].append(f"simple page fetch failed: {error}")
        return result

    page = parse_simple_page(html).get(package, [])
    stable = [v for v in page if not is_prerelease(v)]
    result["index_versions"] = sorted(page, key=version_key)
    result["index_count"] = len(page)
    result["prerelease_count"] = len(page) - len(stable)
    if not page:
        result["failures"].append("simple page contains no installable files")
        return result
    if not stable:
        result["failures"].append("simple page contains only prerelease versions")
        return result

    index_max = max(stable, key=version_key)
    index_min = min(stable, key=version_key)
    result["index_max"] = index_max
    result["index_min"] = index_min
    result["release_time_index_max"] = api["release_times"].get(index_max, "unknown")

    if index_max != api["latest"]:
        result["failures"].append(
            f"simple index max {index_max} != API latest {api['latest']} (stale or truncated page)"
        )
    for locked_version in sorted(locked):
        if locked_version not in page:
            result["failures"].append(f"locked version {locked_version} missing from simple index")
        elif version_key(index_max) < version_key(locked_version):
            result["failures"].append(f"index max {index_max} is below locked version {locked_version}")
    return result


def main() -> int:
    packages = sys.argv[1:] or DEFAULT_PACKAGES
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    locked = load_lock_versions(Path("uv.lock"))

    print(
        f"Auditing {len(packages)} packages against uv.lock "
        f"({'lock found' if locked else 'no lock'}), evidence -> {ARTIFACT_DIR}/"
    )
    print()
    header = (
        f"{'package':15} {'locked':14} {'api_latest':12} {'index_max':12} "
        f"{'index_min':12} {'files':>6}  {'age(index_max)':14} status"
    )
    print(header)
    print("-" * len(header))

    report: list[dict[str, Any]] = []
    any_failure = False
    for package in packages:
        result = audit_package(package, locked.get(package, set()))
        report.append(result)
        (ARTIFACT_DIR / f"{package}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        locked_set = locked.get(package, set())
        locked_text = ",".join(sorted(locked_set)) or "-"
        status = "OK" if not result["failures"] else "FAIL"
        if result["failures"]:
            any_failure = True
        print(
            f"{package:15} {locked_text:14} "
            f"{result.get('api_latest', '?'):12} {result.get('index_max', '?'):12} "
            f"{result.get('index_min', '?'):12} {result.get('index_count', 0):>6}  "
            f"{str(result.get('release_time_index_max', '?')):14} {status}"
        )
        for failure in result["failures"]:
            print(f"                !! {failure}")

    (ARTIFACT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if any_failure:
        print()
        print("RESULT: FAIL -- live index does not serve current data for one or more packages.")
        print("If this fired without any PyPI incident being acknowledged, it matches the")
        print("2026-11 stale-index anomaly: raw responses are in the pypi-index-audit artifact.")
        return 1
    print()
    print("RESULT: OK -- index data is consistent for all audited packages.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
