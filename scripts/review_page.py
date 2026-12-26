"""Build a single-file, offline rating form from a blinded packet."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

FIELDS = ("id", "prompt", "criterion", "continuation")


def public_items(packet: dict) -> list[dict]:
    """Copy only reviewer-facing fields, leaving any additional metadata behind."""
    items = packet.get("items") if isinstance(packet, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("expected a nonempty items array")
    result, seen = [], set()
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict) or any(not isinstance(item.get(k), str) for k in FIELDS):
            raise ValueError(f"item {index} requires four text fields")
        if any(not item[k].strip() for k in ("id", "prompt", "criterion")):
            raise ValueError(f"item {index} requires an ID, prompt and criterion")
        if item["id"] in seen:
            raise ValueError(f"duplicate ID at item {index}")
        seen.add(item["id"])
        result.append({key: item[key] for key in FIELDS})
    return result


def render(packet: dict) -> str:
    items = public_items(packet)
    data = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()
    page = Path(__file__).with_name("review.html.in").read_text(encoding="utf-8")
    # A fixed ASCII alphabet keeps even closing tags out of the HTML parser.
    page = page.replace("@PACKET@", base64.b64encode(data).decode("ascii"))
    page = page.replace("@DIGEST@", hashlib.sha256(data).hexdigest())
    for tag in ("style", "script"):
        content = page.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
        digest = hashlib.sha256(content.encode()).digest()
        page = page.replace(f"@{tag.upper()}@", base64.b64encode(digest).decode("ascii"))
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.packet.resolve():
        parser.error("choose a separate output file")
    try:
        page = render(json.loads(args.packet.read_text(encoding="utf-8")))
    except ValueError as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(page.encode())


if __name__ == "__main__":
    main()
