from __future__ import annotations

import json
import os
import sys

import httpx


def main() -> int:
    question = " ".join(sys.argv[1:]).strip() or "这个博客主要写什么？"
    base = os.environ.get("AGENT_URL", "http://127.0.0.1:8000").rstrip("/")
    token = os.environ.get("X_INTERNAL_TOKEN") or os.environ.get("INTERNAL_TOKEN") or "dev-internal-token"
    with httpx.Client(timeout=120.0) as client:
        with client.stream(
            "POST",
            f"{base}/v1/chat/stream",
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "X-Internal-Token": token,
            },
            json={"message": question, "requestId": "smoke"},
        ) as response:
            response.raise_for_status()
            print(f"HTTP {response.status_code}")
            buffer = ""
            for chunk in response.iter_text():
                buffer += chunk
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    event = ""
                    data = ""
                    for line in frame.splitlines():
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:"):
                            data += line[5:].strip()
                    if not data:
                        continue
                    try:
                        payload = json.loads(data)
                    except json.JSONDecodeError:
                        payload = data
                    print(event, json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())