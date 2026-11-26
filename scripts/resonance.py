from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.model_selection import StratifiedShuffleSplit


ROOT = Path(__file__).resolve().parents[1]


def forms(smiles: str, maximum: int) -> list[str]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return [smiles]
    result = [Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)]
    seen = set(result)
    try:
        supplier = Chem.ResonanceMolSupplier(
            molecule,
            flags=int(Chem.ALLOW_CHARGE_SEPARATION),
            maxStructs=maximum,
        )
        for form in supplier:
            value = Chem.MolToSmiles(
                form, canonical=True, isomericSmiles=True, kekuleSmiles=True
            )
            if value not in seen:
                seen.add(value)
                result.append(value)
            if len(result) >= maximum:
                break
    except Exception:
        pass
    return result


def atomic_csv(frame: pd.DataFrame, target: Path) -> None:
    temporary = target.with_suffix(target.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, target)

