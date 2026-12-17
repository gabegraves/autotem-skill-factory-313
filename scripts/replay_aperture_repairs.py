"""Run the current factory on two archived repairs and the shipped C2 procedure."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

from autotem.factory import FactoryConfig, LLMReply, run_factory_for_task
from autotem.paths import REPO_ROOT

TASK = "center_c2_aperture"
RESULTS = REPO_ROOT / "results"
REPAIRS = RESULTS / "factory/factory_v2_c2_3role" / TASK


def report(log):
    last = json.loads(log.read_text().splitlines()[-1])
    if last["stage"] == "seed_baseline":
        print(f"Original draft     {last['dev_pass_rate']:.0%} passed   (archived)")
    elif not last["stage0_ok"]:
        print("Static check       REJECTED")
        print(*last.get("violations", []), sep="\n")
    elif last.get("dev_pass_rate") is not None:
        print(f"Development        {last['dev_pass_rate']:.0%} passed")
    else:
        print("Initial checks     FAIL")
        print("Feedback          ", ", ".join(last["failure_tags"]))
    return last


def main():
    parent = RESULTS / "tmp"
    parent.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="c2-", dir=parent))
    log = folder / "factory_log.jsonl"
    records = [
        json.loads(s) for s in (REPAIRS / "factory_log.jsonl").read_text().splitlines()
    ]
    candidates = []
    for record in records:
        if record["stage"] in {"repair_1", "repair_2"}:
            source = REPAIRS / (record["attempt_id"] + ".py")
            if (
                hashlib.sha256(source.read_bytes()).hexdigest()[:12]
                != record["code_sha12"]
            ):
                raise ValueError(f"Unexpected source file {source.name}")
            candidates.append(source)
    candidates.append(REPO_ROOT / "skills" / (TASK + ".py"))
    responses = iter(candidates)

    def saved_reply(_prompt):
        source = next(responses)
        report(log)
        print("\nTesting           ", source.name, flush=True)
        return LLMReply(text=source.read_text(), model="saved/" + source.name)

    print("AutoTEM   /   C2 aperture   /   factory replay")
    print("Saved code   ·   fresh Chrome simulations   ·   no new model calls\n")
    cfg = FactoryConfig(
        task=TASK,
        out_dir=folder,
        seed_from_baseline=RESULTS / "baselines/oneshot_codex_gpt63astra_dev6",
        engine="chrome",
        workers=1,
        max_repairs=len(candidates),
        max_premise_escalations=0,
        max_speed_rounds=0,
    )
    run_factory_for_task(cfg, saved_reply)
    last = report(log)
    print("Replay log        ", log.relative_to(REPO_ROOT))
    if not last["passed_all_dev"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
