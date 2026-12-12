from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models.entities import EvalSample
from app.schemas.eval import EvalGroundTruth

SUPPORTED_DOC_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf"}


def import_samples_from_dir(
    db: Session,
    folder: Path,
    *,
    default_split: str = "dev",
) -> list[EvalSample]:
    """Import hand-labelled samples from a folder with one JSON file per image/PDF."""
    if default_split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {default_split!r}")

    src_dir = Path(folder)
    if not src_dir.exists() or not src_dir.is_dir():
        raise FileNotFoundError(f"Sample folder not found: {src_dir}")

    imported: list[EvalSample] = []
    for file_path in sorted(src_dir.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_DOC_EXTENSIONS:
            continue

        json_path = file_path.with_suffix(".json")
        if not json_path.exists():
            continue

        raw_meta = json.loads(json_path.read_text(encoding="utf-8"))
        split = str(raw_meta.get("split") or default_split).strip().lower()
        if split not in ("dev", "test"):
            raise ValueError(f"Invalid split {split!r} in {json_path}")

        gt = EvalGroundTruth.model_validate(raw_meta)
        sample_name = str(raw_meta.get("name") or file_path.stem)
        gt_payload = gt.model_dump(mode="json")
        abs_file = str(file_path.resolve())

        existing = db.scalar(select(EvalSample).where(EvalSample.name == sample_name))
        if existing is not None:
            if existing.split != split:
                raise ValueError(
                    f"Split leakage guard: sample {sample_name!r} is already fixed in "
                    f"split={existing.split!r}, cannot re-import into split={split!r}"
                )
            existing.doc_type = gt.doc_type
            existing.file_path = abs_file
            existing.ground_truth = gt_payload
            imported.append(existing)
        else:
            sample = EvalSample(
                name=sample_name,
                doc_type=gt.doc_type,
                file_path=abs_file,
                ground_truth=gt_payload,
                split=split,
            )
            db.add(sample)
            imported.append(sample)

    db.flush()
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import hand-labelled evaluation samples (one JSON per image/PDF)."
    )
    parser.add_argument("--dir", required=True, help="Directory with image/PDF and JSON pairs")
    parser.add_argument(
        "--split",
        default="dev",
        choices=["dev", "test"],
        help="Default split when JSON does not specify split",
    )
    args = parser.parse_args()

    with SessionLocal() as db:
        with db.begin():
            samples = import_samples_from_dir(db, Path(args.dir), default_split=args.split)
            print(f"Imported/updated {len(samples)} sample(s) from {args.dir}")


if __name__ == "__main__":
    main()
