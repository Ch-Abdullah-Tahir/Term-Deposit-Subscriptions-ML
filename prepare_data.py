"""Extract the three CSVs used by the notebooks from UCI's original download."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile


MEMBERS = {
    "bank.zip": ["bank-full.csv"],
    "bank-additional.zip": [
        "bank-additional/bank-additional-full.csv",
        "bank-additional/bank-additional.csv",
    ],
}


def prepare_data(archive, destination):
    pending = {}
    with ZipFile(archive) as outer:
        for inner_name, members in MEMBERS.items():
            with ZipFile(BytesIO(outer.read(inner_name))) as inner:
                for member in members:
                    target = destination / Path(member).name
                    data = inner.read(member)
                    if target.exists():
                        if target.read_bytes() != data:
                            raise FileExistsError(f"Existing file differs from the archive: {target}")
                        print(f"Already extracted: {target.name}")
                    else:
                        pending[target] = data

    for target, data in pending.items():
        with target.open("xb") as stream:
            stream.write(data)
        print(f"Extracted: {target.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("bank+marketing.zip"))
    args = parser.parse_args()
    prepare_data(args.archive, Path(__file__).resolve().parent)
