#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare the release candidate's frozen/native settings with the app copy."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app_settings", type=Path)
    args = parser.parse_args()
    resource = Path(__file__).resolve().parents[1] / "Sources/DebraillerInference/Resources/document-settings.json"
    baseline = json.loads(resource.read_text(encoding="utf-8"))
    app = json.loads(args.app_settings.read_text(encoding="utf-8"))
    app.pop("natural_scene", None)
    if isinstance(app.get("printed_model"), dict):
        app["printed_model"].pop("package", None)
    differences = [key for key in sorted(app.keys() | baseline.keys()) if key not in app or key not in baseline or app[key] != baseline[key]]
    if differences:
        parser.exit(1, f"Document settings differ in: {', '.join(differences)}\n")
    print("Document settings match the standalone core.")


if __name__ == "__main__":
    main()
