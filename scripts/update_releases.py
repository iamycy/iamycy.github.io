#!/usr/bin/env python3
"""Write _data/releases.json from PyPI version history and GitHub releases.

Set GITHUB_TOKEN to raise the GitHub API rate limit.
The output depends only on the upstream data, so no upstream change means no diff.
Any failed fetch raises, leaving the existing file untouched.
"""

import json
import os
import re
import urllib.request
from pathlib import Path

PACKAGES = ["philtorch", "kamui", "kazane", "torch-fftconv"]
GITHUB_OWNER = "yoyolicoris"
OUTPUT = Path(__file__).resolve().parent.parent / "_data" / "releases.json"
USER_AGENT = "release-list-updater"


def version_key(version):
    """Compare e.g. the tag "v1.0" equal to "1.0.0", and "2.0.0-rc1" to "2.0.0rc1"."""
    # Drop separators around pre-release labels.
    version = re.sub(r"[-_.](?=a|b|rc)|(?<=[abc])[-_.](?=\d)", "", version.lower().removeprefix("v"))
    # Drop trailing ".0"s of the release number.
    return re.sub(r"^(\d+(?:\.\d+)*?)(?:\.0)+(?!\.?\d)", r"\1", version)


def fetch_json(url, token=None):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if token:
        # Unredirected, so the token never follows a redirect to another host.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def pypi_versions(package):
    """Map each version that has files to its spelling and first upload time.

    The time is None if all of its files are yanked.
    """
    releases = fetch_json(f"https://pypi.org/pypi/{package}/json")["releases"]
    versions = {}
    for version, files in releases.items():
        if files:
            times = [f["upload_time_iso_8601"] for f in files if not f.get("yanked")]
            versions[version_key(version)] = version, min(times, default=None)
    return versions


def github_releases(package):
    """Map each tag's version to its non-draft release."""
    token = os.environ.get("GITHUB_TOKEN")
    releases = {}
    page = 1
    while True:
        batch = fetch_json(
            f"https://api.github.com/repos/{GITHUB_OWNER}/{package}/releases"
            f"?per_page=100&page={page}",
            token,
        )
        for release in batch:
            if not release["draft"]:
                releases.setdefault(version_key(release["tag_name"]), release)
        if len(batch) < 100:
            return releases
        page += 1


def package_entries(package):
    uploaded = pypi_versions(package)
    released = github_releases(package)
    entries = []
    for key in uploaded.keys() | released.keys():
        release = released.get(key)
        if key in uploaded:
            version, time = uploaded[key]
            if time is None:  # yanked
                continue
        # Rolling development builds (e.g. a "cuda-dev" wheel channel) are not releases.
        elif release["prerelease"]:
            continue
        else:
            version, time = release["tag_name"].removeprefix("v"), release["published_at"]
        if release:
            url = release["html_url"]
            notes = (release["body"] or "").replace("\r\n", "\n").strip()
        else:
            url = f"https://pypi.org/project/{package}/{version}/"
            notes = ""
        entry = {
            "package": package,
            "version": version,
            "date": time[:10],
            "url": url,
            # One item per line keeps the data file and its diffs readable.
            "notes": notes.splitlines(),
        }
        entries.append(((time, package, version), entry))
    if not entries:
        # An empty response must not overwrite the data file.
        raise RuntimeError(f"No releases found for {package}")
    return entries


def main():
    entries = [item for package in PACKAGES for item in package_entries(package)]
    entries.sort(key=lambda item: item[0], reverse=True)
    text = json.dumps([entry for _, entry in entries], indent=2, ensure_ascii=False)

    OUTPUT.parent.mkdir(exist_ok=True)
    partial = OUTPUT.with_name(OUTPUT.name + ".tmp")
    partial.write_text(text + "\n", encoding="utf-8")
    partial.replace(OUTPUT)


if __name__ == "__main__":
    main()
