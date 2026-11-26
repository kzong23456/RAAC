"""RIGR-style resonance-invariant feature mask for the ACANET backbone."""

from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors

from clsar.feature import Gen39AtomFeatures


def topology_fingerprint(molecule: Chem.Mol, n_bits: int = 2048) -> torch.Tensor:
    invariants = [atom.GetAtomicNum() * 16 + min(atom.GetDegree(), 15) for atom in molecule.GetAtoms()]
    fingerprint = rdMolDescriptors.GetMorganFingerprintAsBitVect(
        molecule,
        radius=2,
        nBits=n_bits,
        invariants=invariants,
        useBondTypes=False,
        useChirality=False,
    )
    values = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, values)
    return torch.from_numpy(values).unsqueeze(0)


class InvariantACANetFeatures:
    """Keep only symbol, degree, H count, connectivity, and ring membership.

    Dimensions stay 39/10 so the ACANET architecture and parameter count remain
    exactly matched to the native control. Excluded channels are fixed to zero.
    """

    def __init__(self) -> None:
        self.native = Gen39AtomFeatures()
        self.in_channels = self.native.in_channels
        self.edge_dim = self.native.edge_dim
        self.name = "AT39_RIGR_MASK"

    def __call__(self, data):
        data = self.native(data)
        atom_mask = torch.zeros(self.in_channels, dtype=data.x.dtype)
        atom_mask[0:22] = 1  # element symbol and topological degree
        atom_mask[31:36] = 1  # total number of hydrogens
        data.x = data.x * atom_mask
        if data.edge_attr.numel():
            edge_mask = torch.zeros(self.edge_dim, dtype=data.edge_attr.dtype)
            edge_mask[5] = 1  # ring membership
            data.edge_attr = data.edge_attr * edge_mask
        molecule = Chem.MolFromSmiles(data.smiles)
        if molecule is None:
            raise ValueError(f"invalid SMILES: {data.smiles}")
        data.fp_smiles = topology_fingerprint(molecule)
        # Murcko extraction can assign different terminal hydrogens after a
        # charge-separated resonance parse. Reuse the strictly topological
        # fingerprint for both ACA-loss similarity channels.
        data.fp_scaffold = data.fp_smiles.clone()
        return data
