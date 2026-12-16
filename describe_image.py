"""Run the Mirage vision model locally on one image.

First run downloads the native engine and the Mirage weights (~22 MB) into the
user cache (~/.cache/cactus). Inference is fully local.

Examples
--------
Basic description:
    .venv/Scripts/python.exe describe_image.py samples/overview.png

Ask for specific sections:
    .venv/Scripts/python.exe describe_image.py photo.jpg --sections objects text --fields bbox

Structured extraction (form is JSON):
    .venv/Scripts/python.exe describe_image.py photo.jpg --extract "{\"animal\": {\"enum\": [\"dog\", \"cat\"]}}"

Use a local weight file instead of the cached/downloaded one:
    .venv/Scripts/python.exe describe_image.py photo.jpg --weights path/to/mirage.cact
"""

import argparse
import json
import os
import sys

# Opt out of anonymous usage counts before importing the package.
os.environ.setdefault("CACTUS_TELEMETRY", "0")

import cactus  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mirage local vision inference")
    p.add_argument("image", help="Path to an image file (png/jpg/...).")
    p.add_argument("--language", default=None,
                   help="Output language: en, de, fr, es, it, nl, pl.")
    p.add_argument("--sections", nargs="*", default=None,
                   help="Output sections for describe, e.g. objects text scene.")
    p.add_argument("--fields", nargs="*", default=None,
                   help="Extra fields, e.g. bbox mask.")
    p.add_argument("--keywords", nargs="*", default=None,
                   help="Optional keywords to bias the vision reader.")
    p.add_argument("--extract", default=None,
                   help="JSON form describing fields to extract.")
    p.add_argument("--weights", default=None,
                   help="Optional path to a local mirage .cact weights file.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not os.path.isfile(args.image):
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 2

    vision = cactus.Mirage(weights=args.weights) if args.weights else cactus.Mirage()

    if args.extract:
        try:
            form = json.loads(args.extract)
        except json.JSONDecodeError as exc:
            print(f"Invalid --extract JSON: {exc}", file=sys.stderr)
            return 2
        result = vision.extract(args.image, form)
    else:
        settings = {}
        if args.sections:
            settings["sections"] = args.sections
        if args.fields:
            settings["fields"] = args.fields
        if args.keywords:
            settings["keywords"] = args.keywords
        if args.language:
            settings["language"] = args.language
        result = vision.describe(args.image, **settings)

    if isinstance(result, str):
        print(result)
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
