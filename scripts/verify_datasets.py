import os
import json
from pathlib import Path


def verify_dataset(name, path, expected_keys=None, min_files=0):
    """Verify a dataset directory exists and has minimum expected content."""
    p = Path(path)
    if not p.exists():
        print(f"❌ {name}: Directory not found at {path}")
        return False

    if p.is_dir():
        file_count = sum(1 for _ in p.rglob("*") if _.is_file())
        print(
            f"{'✅' if file_count >= min_files else '⚠️'} {name}: "
            f"{file_count} files found (expected >= {min_files})"
        )

    # Check JSON annotation files if specified
    if expected_keys:
        for key_file in expected_keys:
            fp = p / key_file
            if fp.exists():
                if fp.suffix == ".json":
                    with open(fp) as f:
                        data = json.load(f)
                    print(f"   ✅ {key_file}: {len(data)} entries")
                else:
                    print(
                        f"   ✅ {key_file}: exists "
                        f"({fp.stat().st_size / 1e6:.1f} MB)"
                    )
            else:
                print(f"   ❌ {key_file}: MISSING")
                return False
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("DATASET VERIFICATION")
    print("=" * 60)

    verify_dataset("RSVQA-HR", "data/rsvqa/hr", min_files=100)
    verify_dataset("VRSBench", "data/vrsbench", min_files=50)
    verify_dataset("CDVQA", "data/cdvqa", min_files=50)
    verify_dataset(
        "BigEarthNet-S2",
        "data/bigearthnet/BigEarthNet-S2-v1.0",
        min_files=1000,
    )
    verify_dataset(
        "BigEarthNet-S1",
        "data/bigearthnet/BigEarthNet-S1-v1.0",
        min_files=1000,
    )

    print("\n" * 1)
    print("=" * 60)
    print("Run complete. Fix any ❌ items before proceeding.")
