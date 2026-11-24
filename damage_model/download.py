"""Downloads the datasets into damage_model/data/.

    python -m damage_model.download artefact    # ARTeFACT from Hugging Face, about 4 GB
    python -m damage_model.download muraldh     # prints how to get MuralDH (browser download)
"""
import sys

from .config import DATA_DIR

ARTEFACT_REPO = "danielaivanova/damaged-media"
ARTEFACT_REVISION = "eabf09542f871c6c61147474408704152e08f831"  # pinned, so results stay reproducible


def artefact():
    from huggingface_hub import snapshot_download
    path = snapshot_download(ARTEFACT_REPO, repo_type="dataset", revision=ARTEFACT_REVISION,
                             local_dir=DATA_DIR / "artefact", max_workers=4)
    print(f"ARTeFACT is in {path}")


def muraldh():
    print(f"""MuralDH (CC0) can only be downloaded in a browser:
  1. Open https://datadryad.org/dataset/doi:10.5061/dryad.bnzs7h4jd
  2. Download MuralDH.zip (7.7 GB)
  3. Unzip it into {DATA_DIR / 'muraldh'}
  4. Run  python -m damage_model.inspect_data muraldh  and fill in MURALDH in damage_model/config.py""")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    {"artefact": artefact, "muraldh": muraldh}.get(which, lambda: print(__doc__))()
