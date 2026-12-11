"""Download immutable public experiment inputs and record their checksums."""

from datetime import datetime
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


HUB = "https://huggingface.co"
QE = f"{HUB}/datasets/ailsntua/QEvasion/resolve/3afc18f0b582b3cfdb927822cff57ddc6e871f9c"
QNLI = f"{HUB}/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
MINILM = f"{HUB}/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
INPUTS = {
    "qevasion/train.parquet": f"{QE}/data/train-00000-of-00001.parquet",
    "qevasion/test.parquet": f"{QE}/data/test-00000-of-00001.parquet",
    "qnli/train.parquet": f"{QNLI}/qnli/train-00000-of-00001.parquet",
    "qnli/validation.parquet": f"{QNLI}/qnli/validation-00000-of-00001.parquet",
    "minilm/tokenizer.json": f"{MINILM}/tokenizer.json",
    "minilm/model.onnx": f"{MINILM}/onnx/model_qint8_avx512_vnni.onnx",
}


def main():
    root = Path(__file__).resolve().parent / "inputs"
    manifest_path = root / "manifest.json"
    old_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest = {}
    for name, url in INPUTS.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        previous = old_manifest.get(name, {})
        if target.exists() and previous.get("url") == url:
            with target.open("rb") as existing:
                if previous["sha256"] == file_digest(existing, "sha256").hexdigest():
                    manifest[name] = previous
                    continue
        print(f"Downloading {name}", flush=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            temp_path = Path(temporary.name)
            try:
                with urlopen(f"{url}?download=true", timeout=90) as response:
                    copyfileobj(response, temporary)
                temporary.close()
                temp_path.replace(target)
            finally:
                temp_path.unlink(missing_ok=True)
        with target.open("rb") as downloaded:
            checksum = file_digest(downloaded, "sha256").hexdigest()
        manifest[name] = {
            "url": url,
            "sha256": checksum,
            "bytes": target.stat().st_size,
            "downloaded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        pending = manifest_path.with_suffix(".tmp")
        pending.write_text(json.dumps(old_manifest | manifest, indent=2) + "\n")
        pending.replace(manifest_path)
    print(f"Verified {len(manifest)} inputs in {root}", flush=True)


if __name__ == "__main__":
    main()
