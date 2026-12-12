"""Build clean portable Phase 3 training ZIP and prepare Kaggle launcher notebook payload."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from amb.ml.experiments import build_portable_training_zip


def prepare_kaggle_bundle(repo_root: Path, out_dir: Path) -> dict:
    """Create canonical portable ZIP (excluding raw schematics/data/secrets) and Kaggle notebook."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "amb_phase3_train_pkg.zip"
    info = build_portable_training_zip(repo_root, zip_path)

    src_nb_path = repo_root / "notebooks" / "phase3_gpu_train.ipynb"
    nb = json.loads(src_nb_path.read_text(encoding="utf-8"))

    b64_str = base64.b64encode(zip_path.read_bytes()).decode("ascii")
    # Inject a compact verified payload cell right at index 1 only inside data_v2/kaggle_pkg copy
    chunk_size = 100
    b64_lines = [b64_str[i : i + chunk_size] for i in range(0, len(b64_str), chunk_size)]
    inject_source = [
        "# Verified portable canonical AMB source bundle (injected at submission time)\n",
        "import base64, hashlib\n",
        "from pathlib import Path\n",
        f"EXPECTED_PKG_SHA256 = {info['sha256']!r}\n",
        "PKG_B64 = (\n",
        *[f"    {line!r}\n" for line in b64_lines],
        ")\n",
        "Path('amb_phase3_train_pkg.zip').write_bytes(base64.b64decode(PKG_B64))\n",
        "actual_sha = hashlib.sha256(Path('amb_phase3_train_pkg.zip').read_bytes()).hexdigest()\n",
        "assert actual_sha == EXPECTED_PKG_SHA256, f'SHA mismatch: {actual_sha} != {EXPECTED_PKG_SHA256}'\n",
        "print('Wrote verified amb_phase3_train_pkg.zip bytes=', Path('amb_phase3_train_pkg.zip').stat().st_size, 'sha256=', actual_sha[:16])\n",
    ]
    inject_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": inject_source,
    }
    nb["cells"].insert(1, inject_cell)

    kaggle_nb_path = out_dir / "phase3_gpu_train_kaggle.ipynb"
    kaggle_nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    manifest = {
        "zip": info,
        "source_notebook": str(src_nb_path),
        "kaggle_notebook": str(kaggle_nb_path),
        "kaggle_notebook_bytes": kaggle_nb_path.stat().st_size,
    }
    (out_dir / "package_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Also build compact deterministic tar.xz overlay of uncommitted Phase 3 source edits for chunked MCP upload
    import hashlib
    import io
    import tarfile

    overlay_files = [
        "pyproject.toml",
        "requirements.txt",
        "src/amb/cli.py",
        *[p.relative_to(repo_root).as_posix() for p in sorted((repo_root / "src" / "amb" / "ml").rglob("*.py"))],
    ]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as tf:
        for rel in overlay_files:
            src_f = repo_root / rel
            ti = tf.gettarinfo(str(src_f), arcname=rel)
            ti.mtime = 0
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            with src_f.open("rb") as fh:
                tf.addfile(ti, fh)
    xz_bytes = buf.getvalue()
    xz_path = out_dir / "phase3_overlay.tar.xz"
    xz_path.write_bytes(xz_bytes)
    xz_sha = hashlib.sha256(xz_bytes).hexdigest()
    b64_all = base64.b64encode(xz_bytes).decode("ascii")
    n_chunks = 4
    csize = (len(b64_all) + n_chunks - 1) // n_chunks
    for ci in range(n_chunks):
        part = b64_all[ci * csize : (ci + 1) * csize]
        (out_dir / f"overlay_chunk_{ci + 1}.txt").write_text(part, encoding="ascii")

    manifest["overlay_xz"] = {
        "path": str(xz_path),
        "sha256": xz_sha,
        "bytes": len(xz_bytes),
        "b64_len": len(b64_all),
        "chunks": n_chunks,
        "files": overlay_files,
    }
    (out_dir / "package_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Package canonical AMB code for Phase 3 Kaggle GPU training.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path("data_v2/kaggle_pkg"))
    args = parser.parse_args()
    manifest = prepare_kaggle_bundle(args.repo_root, args.output_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
