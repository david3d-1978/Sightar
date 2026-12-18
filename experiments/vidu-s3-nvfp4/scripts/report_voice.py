"""Report browser end-to-end timings without including private transcripts."""
import argparse
import json
from pathlib import Path
from statistics import median


def report(folder):
    rows = []
    for path in (folder / "turns.json", folder / "repeat/turns.json"):
        if rows and not path.exists():
            break
        turns = json.loads(path.read_text(encoding="utf8"))
        if [item["turn"] for item in turns] != list(range(8)):
            raise ValueError(f"Incomplete session: {path}")
        for item in turns:
            if item["turn"] in (1, 4):
                if item["cutMs"] is None:
                    raise ValueError("Missing interruption")
            elif not item["complete"] or item["expected"] != item["frames"]:
                raise ValueError("Incomplete response")
        rows.extend(turns)
    end = [r["endToPlay"] for r in rows]
    return {
        "turns": len(rows),
        "sessionFirstMs": end[::8],
        "medianMs": median(end),
        "maxMs": max(end),
        "under2s": sum(v < 2000 for v in end),
        "cutMs": [r["cutMs"] for r in rows if r["cutMs"] is not None],
        "maxTurnSyncP95Ms": max(r["syncP95"] for r in rows),
        "gapsMs": [r["gapMs"] for r in rows if r["gapMs"]],
        "medianStagesMs": {k: median(r[k] for r in rows)
                           for k in ("endpoint", "token", "pcm", "jpeg", "play")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(report(parser.parse_args().folder), indent=2))
