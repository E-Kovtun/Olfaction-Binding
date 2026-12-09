"""Build the one-time LORAX cache (tokenised SMILES + padded proteins)."""
import pathlib
import sys

ROOT = str(pathlib.Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT)
from orbind import regimes  # noqa: E402
from orbind.lorax_extractor import LoraxExtractor, build_lorax_cache  # noqa: E402

OUT = f"{ROOT}/data/processed/lorax_cache/m2or_chemberta_esm3"
pairs = regimes.full_full_pairs()
ext = LoraxExtractor(
    name="cls",
    protein_path=f"{ROOT}/data/embeddings/proteins/esm3_per_residue_m2or.npz",
    task="classification",
    max_smiles_len=256,
)
build_lorax_cache(ext, pairs, OUT)
