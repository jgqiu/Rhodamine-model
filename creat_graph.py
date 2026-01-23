import random
import numpy as np
import pandas as pd
import torch

from rdkit import Chem
from rdkit.Chem.rdchem import BondType as BT
from rdkit.Chem import AllChem
from rdkit.Chem import rdFreeSASA
from torch_geometric.data import Data


def creat_graph_data(mols):
    ATOM_LIST = list(range(1, 119))
    Hybri_list = [
        Chem.rdchem.HybridizationType.OTHER,
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP2D,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
        Chem.rdchem.HybridizationType.UNSPECIFIED,
    ]
    Aromatic_list = [True, False]
    BOND_LIST = [BT.SINGLE, BT.DOUBLE, BT.TRIPLE, BT.AROMATIC]
    BONDDIR_LIST = [
        Chem.rdchem.BondDir.NONE,
        Chem.rdchem.BondDir.ENDUPRIGHT,
        Chem.rdchem.BondDir.ENDDOWNRIGHT,
    ]

    Graph_data = []
    Failed_data = []

    for mol in mols:
        if mol is None:
            Failed_data.append(mol)
            continue

        type_idx = []
        val = []
        degree = []
        Hybri = []
        Aromatic = []
        HsNum = []
        charge = []
        SASA = []

        hmol = Chem.AddHs(mol)
        if AllChem.EmbedMolecule(hmol, randomSeed=4) < 0:
            Failed_data.append(mol)
            continue

        radii = rdFreeSASA.classifyAtoms(hmol)
        rdFreeSASA.CalcSASA(hmol, radii)
        AllChem.ComputeGasteigerCharges(mol)

        skip = False
        for atom in mol.GetAtoms():
            atomic_num = atom.GetAtomicNum()
            if atomic_num == 0:
                Failed_data.append(mol)
                skip = True
                break

            type_idx.append(ATOM_LIST.index(atomic_num) + 1)
            val.append(atom.GetTotalValence() + 1)
            degree.append(atom.GetTotalDegree() + 1)
            Hybri.append(Hybri_list.index(atom.GetHybridization()) + 1)
            Aromatic.append(Aromatic_list.index(atom.GetIsAromatic()) + 1)
            HsNum.append(atom.GetTotalNumHs() + 1)

            q = atom.GetDoubleProp("_GasteigerCharge")
            if q != q:
                q = 0.0
            charge.append(round(float(q), 4))

        if skip:
            continue

        for i in range(mol.GetNumAtoms()):
            SASA.append(round(float(hmol.GetAtoms()[i].GetProp("SASA")), 3))

        x1 = torch.tensor(type_idx, dtype=torch.float).view(-1, 1)
        x2 = torch.tensor(val, dtype=torch.float).view(-1, 1)
        x3 = torch.tensor(degree, dtype=torch.float).view(-1, 1)
        x4 = torch.tensor(Hybri, dtype=torch.float).view(-1, 1)
        x5 = torch.tensor(Aromatic, dtype=torch.float).view(-1, 1)
        x6 = torch.tensor(HsNum, dtype=torch.float).view(-1, 1)
        x7 = torch.tensor(charge, dtype=torch.float).view(-1, 1)
        x8 = torch.tensor(SASA, dtype=torch.float).view(-1, 1)
        x = torch.cat([x1, x2, x3, x4, x5, x6, x7, x8], dim=-1)

        row, col, edge_feat = [], [], []
        for bond in mol.GetBonds():
            start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            row += [start, end]
            col += [end, start]

            bt = BOND_LIST.index(bond.GetBondType()) + 1
            bd = BONDDIR_LIST.index(bond.GetBondDir()) + 1

            edge_feat.append([bt, bd])
            edge_feat.append([bt, bd])

        edge_index = torch.tensor([row, col], dtype=torch.long)
        edge_attr = torch.tensor(np.array(edge_feat), dtype=torch.long)

        Graph_data.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr))

    return Graph_data, Failed_data
