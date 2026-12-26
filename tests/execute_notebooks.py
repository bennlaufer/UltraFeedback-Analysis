import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    for path in sorted((REPO_ROOT / "analysis").glob("*.ipynb")):
        started = time.perf_counter()
        nb = nbformat.read(path, as_version=4)
        NotebookClient(
            nb,
            kernel_name="python3",
            timeout=1800,
            resources={"metadata": {"path": str(REPO_ROOT)}},
        ).execute()
        nbformat.write(nb, path)
        print(f"{path.name}: {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
