"""Entry point for ``inspect_dataset`` jobs: facts-only report of a dataset on Drive.

Config (``configs/inspect/*.yaml``)::

    inspect:
      samples_per_type: 5
      seed: 0
      find_duplicates: true
"""

from __future__ import annotations

import json
import sys

from oilspill.cli._common import EXIT_BAD_INPUT, EXIT_OK, parse_args, start_run, write_metrics
from oilspill.data.inspection import inspect_dataset, report_to_markdown


def main(argv: list[str] | None = None) -> int:
    args = parse_args("Inspect a dataset folder and write a format report.", argv)
    try:
        cfg = start_run(args, "inspect_dataset").get("inspect", {})
    except Exception as e:
        print(f"ERROR: cannot read config {args.config.name}: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if not args.dataset_dir.is_dir():
        print(
            f"ERROR: dataset folder not found on Drive: datasets/{args.dataset_dir.name}. "
            "Upload the dataset there first.",
            file=sys.stderr,
        )
        return EXIT_BAD_INPUT

    report = inspect_dataset(
        args.dataset_dir,
        samples_per_type=int(cfg.get("samples_per_type", 5)),
        seed=int(cfg.get("seed", 0)),
        find_duplicates=bool(cfg.get("find_duplicates", True)),
    )
    out = args.run_dir / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "inspection.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out / "inspection.md").write_text(report_to_markdown(report), encoding="utf-8")
    write_metrics(
        args,
        {
            "file_count": report["file_count"],
            "total_bytes": report["total_bytes"],
            "extension_count": len(report["extensions"]),
            "sampled_files": len(report["samples"]),
            "exact_duplicate_groups": len(report.get("exact_duplicate_groups", [])),
        },
    )
    print(f"Inspected {report['file_count']} files; report in outputs/inspection.md")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
