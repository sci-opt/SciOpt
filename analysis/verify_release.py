#!/usr/bin/env python3
"""Run the same offline gate exposed by ``sciopt-reproduce verify``."""

from __future__ import annotations

import json

from sciopt.reproduce.verify import verify_offline


def main() -> int:
    report = verify_offline()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
