"""Local coordinator export, including all prefilled samples."""
import argparse
from pathlib import Path

from common import DATA, ROOT
from storage import Store


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--db", type=Path, default=ROOT/"work/labels.sqlite")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    store = Store(args.data, args.db)
    files = store.exports()
    args.out.mkdir(parents=True)
    for name, data in files.items():
        (args.out/name).write_bytes(data)
    print(store.batch_id, args.out)
