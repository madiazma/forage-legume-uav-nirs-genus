import re
from pathlib import Path

PATTERN_NAME = re.compile(r"^O3Multi(\d{2})(\d{2})(\d{4})", re.IGNORECASE)


def discover_orthomosaics(folder, extensions=(".tif", ".tiff")):
    folder = Path(folder)
    found = {}

    for file in sorted(folder.iterdir()):
        if file.suffix.lower() not in extensions:
            continue

        match = PATTERN_NAME.match(file.stem)
        if not match:
            continue

        day, month, year = match.groups()
        date_iso = f"{year}-{month}-{day}"

        if date_iso in found:
            print(f"WARNING: duplicated date {date_iso} -> "
                  f"'{found[date_iso].name}' and '{file.name}'. "
                  f"Keeping the first one found.")
            continue

        found[date_iso] = file

    return dict(sorted(found.items(), key=lambda kv: kv[0]))


if __name__ == "__main__":
    import tempfile

    names_test = [
        "O3Multi15092024_transparent_mosaic_group1.tif",
        "O3Multi01072024.tif",
        "O3Multi20112024.tif",
        "otra_cosa_no_relacionada.tif",
        "O3RGB15092024.tif",
    ]

    with tempfile.TemporaryDirectory() as tmp:
        folder_tmp = Path(tmp)
        for name in names_test:
            (folder_tmp / name).touch()

        result = discover_orthomosaics(folder_tmp)

        print("O3Multi orthomosaics found (chronological order):")
        for date, path in result.items():
            print(f"  {date} -> {path.name}")
