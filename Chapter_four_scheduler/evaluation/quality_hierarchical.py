"""Run the frozen RP1 lower policy on the U1 four-allocation diagnostic."""

import argparse
import json
from pathlib import Path

from allocation.coordinator import FactoryCoordinator
from model import FactoryAssignment, load_instance


def run(instance_path, assignments_dir, checkpoints, output):
    instance = load_instance(instance_path)
    output = Path(output)
    rows = []
    for checkpoint in checkpoints:
        checkpoint = Path(checkpoint)
        seed_dir = output / checkpoint.parent.name
        for assignment_file in sorted(Path(assignments_dir).glob("*_fixed.json")):
            data = json.loads(assignment_file.read_text(encoding="utf-8"))
            assignment = FactoryAssignment(tuple(tuple(x) for x in data["schedule"]["assignments"]["order_to_factory"]))
            coordinator = FactoryCoordinator(instance, lower_policy="mappo", lower_checkpoint=checkpoint)
            feedback = coordinator.execute(assignment)
            record = {
                "checkpoint": str(checkpoint),
                "assignment": assignment_file.stem,
                "order_to_factory": list(assignment.order_to_factory),
                "Cmax": feedback.Cmax,
                "valid": feedback.metrics["independent_validation"],
                "factories": feedback.factory_runs,
                "schedule": feedback.schedule.to_dict(),
            }
            path = seed_dir / (assignment_file.stem.replace("_fixed", "") + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
            rows.append({"checkpoint": str(checkpoint), "seed": seed_dir.name, "assignment": assignment_file.stem,
                         "Cmax": feedback.Cmax, "valid": record["valid"],
                         "factory_Cmax": {k: v["Cmax"] for k, v in feedback.factory_runs.items()}})
    (output / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", required=True)
    parser.add_argument("--assignments", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.instance, args.assignments, args.checkpoints, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
