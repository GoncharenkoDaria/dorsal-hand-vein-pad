"""Download the optional 16 public documentation illustrations for the FSBE check."""

import argparse
import json
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import certifi

BASE = "https://www.idiap.ch/software/bob/docs/bob/bob.db.verafinger"
SUFFIX = {
    ("full", "bf"): "",
    ("cropped", "bf"): "1",
    ("full", "pa"): "2",
    ("cropped", "pa"): "3",
}


def get_examples(folder):
    expected = json.loads(
        Path(__file__).with_name("vera029_sha256.json").read_text("utf-8")
    )
    ctx = ssl.create_default_context()
    ctx.load_verify_locations(certifi.where())

    def download(pair):
        name, digest = pair
        view, cat, filename = name.split("/")
        if filename not in {f"029_{s}_{i}.png" for s in "LR" for i in [1, 2]}:
            raise ValueError("Unexpected example name")
        src = filename[:-4] + SUFFIX[view, cat] + ".png"
        dest = folder / name
        if not dest.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Invalid path")
        if dest.exists():
            if sha256(dest.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{name}: контрольная сумма не совпала")
            return name
        error = "mismatch"
        for release in (
            "v2.0.6",
            "stable",
            "master",
            "v2.0.5",
            "v2.0.6",
            "stable",
            "v2.0.5",
        ):
            try:
                url = f"{BASE}/{release}/_images/{src}"
                with urllib.request.urlopen(url, timeout=10, context=ctx) as stream:
                    data = stream.read(2_000_000)
                if sha256(data).hexdigest() != digest:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(data)
                return name
            except OSError as e:
                error = str(e)
        raise RuntimeError(f"Документация недоступна или обновилась. {name} ({error})")

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download, pair) for pair in expected.items()]
        errors = []
        for f in futures:
            try:
                print("OK", f.result(), flush=True)
            except (OSError, ValueError, RuntimeError) as e:
                errors.append(str(e))
        if errors:
            raise SystemExit(
                "\n".join(errors)
                + "\nПовторите команду. Проверенные файлы останутся в папке."
            )
    (folder / ".verified").write_text(
        "16 files, public examples of participant 029\n", "utf-8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path(".cache/vera"))
    get_examples(cli.parse_args().out)
