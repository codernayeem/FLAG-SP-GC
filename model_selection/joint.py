"""Stage J (PLAN.md) and labelled extensions: named configurations, several seeds, results/joint.csv.

    python model_selection/joint.py NAME --face a,b --voice c,d --over '{"train.batch": 1024}' --seeds 0,1,2,3,4
    (--face / --voice 'system' = the system's set)
"""

from __future__ import annotations

import argparse
import json

import core as C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--face", default="system")
    ap.add_argument("--voice", default="system")
    ap.add_argument("--over", default="{}")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    face = None if a.face == "system" else a.face.split(",")
    voice = None if a.voice == "system" else a.voice.split(",")
    over = json.loads(a.over) or None
    for s in map(int, a.seeds.split(",")):
        C.run(a.name, C.RESULTS / "joint.csv", face, voice, over, s)


if __name__ == "__main__":
    main()
