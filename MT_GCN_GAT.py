import random
import pickle
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import random_split
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, GATConv, global_max_pool as gmp

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from creat_graph import creat_graph_data, standardize_smi


def H_Bond(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    hbd = rdMolDescriptors.CalcNumLipinskiHBD(mol)
    hba = rdMolDescriptors.CalcNumLipinskiHBA(mol)
    return [hba, hbd]


class MoleculeSolventDataset(torch.utils.data.Dataset):
    def __init__(self, graph_data, solvent_tensors, labels_2d):
        self.graph_data = graph_data
        self.solvent_tensors = solvent_tensors
        self.labels_2d = labels_2d

    def __len__(self):
        return len(self.graph_data)

    def __getitem__(self, idx):
        graph = self.graph_data[idx]
        solv = self.solvent_tensors[idx]
        y = torch.tensor(self.labels_2d[idx], dtype=torch.float32)
        return graph, solv, y


class GATMT(nn.Module):
    def __init__(self, hidden_dim, heads, output_dim, dropout, ln_dim_out, fc3_out, fc4_out, out_solv):
        super().__init__()
        self.g1 = GATConv(8, hidden_dim, heads=heads, dropout=dropout)
        self.g2 = GATConv(hidden_dim * heads, hidden_dim * heads, dropout=dropout)
        self.g3 = GATConv(hidden_dim * heads, output_dim, dropout=dropout)

        self.bn1 = nn.BatchNorm1d(hidden_dim * heads)
        self.bn2 = nn.BatchNorm1d(hidden_dim * heads)
        self.bn3 = nn.BatchNorm1d(output_dim)

        self.fc_graph = nn.Linear(output_dim, ln_dim_out)
        self.fc_solv = nn.Linear(7, out_solv)
        self.fc3 = nn.Linear(ln_dim_out + out_solv, fc3_out)
        self.fc4 = nn.Linear(fc3_out, fc4_out)
        self.out = nn.Linear(fc4_out, 2)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph_data, solvent_tensor):
        x, edge_index, batch = graph_data.x, graph_data.edge_index, graph_data.batch

        x = self.relu(self.g1(x, edge_index))
        x = self.bn1(x)
        x = self.relu(self.g2(x, edge_index))
        x = self.bn2(x)
        x = self.relu(self.g3(x, edge_index))
        x = self.bn3(x)

        h = gmp(x, batch)
        g = self.relu(self.fc_graph(h))

        s = self.relu(self.fc_solv(solvent_tensor))

        z = torch.cat([g, s], dim=1)
        z = self.relu(self.fc3(z))
        z = self.relu(self.fc4(z))
        z = self.dropout(z)
        return self.out(z)


class GCNMT(nn.Module):
    def __init__(self, hidden_dim, width1, width2, dropout, ln_dim_out, fc3_out, fc4_out, out_solv):
        super().__init__()
        self.g1 = GCNConv(8, hidden_dim)
        self.g2 = GCNConv(hidden_dim, hidden_dim * width1)
        self.g3 = GCNConv(hidden_dim * width1, hidden_dim * width2)

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim * width1)
        self.bn3 = nn.BatchNorm1d(hidden_dim * width2)

        self.fc_graph = nn.Linear(hidden_dim * width2, ln_dim_out)
        self.fc_solv = nn.Linear(7, out_solv)
        self.fc3 = nn.Linear(ln_dim_out + out_solv, fc3_out)
        self.fc4 = nn.Linear(fc3_out, fc4_out)
        self.out = nn.Linear(fc4_out, 2)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph_data, solvent_tensor):
        x, edge_index, batch = graph_data.x, graph_data.edge_index, graph_data.batch

        x = self.relu(self.g1(x, edge_index))
        x = self.bn1(x)
        x = self.relu(self.g2(x, edge_index))
        x = self.bn2(x)
        x = self.relu(self.g3(x, edge_index))
        x = self.bn3(x)

        h = gmp(x, batch)
        g = self.relu(self.fc_graph(h))

        s = self.relu(self.fc_solv(solvent_tensor))

        z = torch.cat([g, s], dim=1)
        z = self.relu(self.fc3(z))
        z = self.relu(self.fc4(z))
        z = self.dropout(z)
        return self.out(z)


def run_one_train(model, train_loader, test_loader, device, epochs, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        for graph, solv, y in train_loader:
            graph = graph.to(device)
            solv = solv.to(device)
            y = y.to(device)

            pred = model(graph, solv)
            loss = loss_fn(pred, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            total = 0.0
            n = 0
            for graph, solv, y in test_loader:
                graph = graph.to(device)
                solv = solv.to(device)
                y = y.to(device)
                pred = model(graph, solv)
                total += float(loss_fn(pred, y).item()) * int(y.size(0))
                n += int(y.size(0))

        print(f"Epoch {epoch+1:03d} | TestLoss {total / max(1, n):.6f}")


csv_path = overlapped_csv
output_pkl_path = graph_pkl_path

train_ratio = train_ratio
batch_size = batch_size
epochs = epochs
lr = lr

use_model = use_model

gat_hidden_dim = gat_hidden_dim
gat_heads = gat_heads
gat_output_dim = gat_output_dim
gat_dropout = gat_dropout
gat_ln_dim_out = gat_ln_dim_out
gat_fc3_out = gat_fc3_out
gat_fc4_out = gat_fc4_out
gat_out_solv = gat_out_solv

gcn_hidden_dim = gcn_hidden_dim
gcn_width1 = gcn_width1
gcn_width2 = gcn_width2
gcn_dropout = gcn_dropout
gcn_ln_dim_out = gcn_ln_dim_out
gcn_fc3_out = gcn_fc3_out
gcn_fc4_out = gcn_fc4_out
gcn_out_solv = gcn_out_solv


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv(csv_path)

tensor_list = []
for _, row in df.iterrows():
    smiles = row["solvent(SMILES)"]
    properties = row[4:].values
    hba_hbd = H_Bond(smiles)
    full = list(properties) + hba_hbd
    tensor_list.append(torch.tensor(full, dtype=torch.float32))

smis = df["SMILES"].tolist()
abs_list = df["absorption"].tolist()
emi_list = df["emission"].tolist()
labels_2d = list(zip(abs_list, emi_list))

mols = []
for s in smis:
    s = standardize_smi(s)
    mols.append(Chem.MolFromSmiles(s))

graphs, _ = creat_graph_data(mols, output_pkl_path)

graph_data = []
for g in graphs:
    graph_data.append(Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr))

dataset = MoleculeSolventDataset(graph_data=graph_data, solvent_tensors=tensor_list, labels_2d=labels_2d)

n_train = int(len(dataset) * train_ratio)
n_test = len(dataset) - n_train
train_set, test_set = random_split(dataset, [n_train, n_test])

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

if use_model == "gat":
    model = GATMT(
        hidden_dim=gat_hidden_dim,
        heads=gat_heads,
        output_dim=gat_output_dim,
        dropout=gat_dropout,
        ln_dim_out=gat_ln_dim_out,
        fc3_out=gat_fc3_out,
        fc4_out=gat_fc4_out,
        out_solv=gat_out_solv,
    ).to(device)
elif use_model == "gcn":
    model = GCNMT(
        hidden_dim=gcn_hidden_dim,
        width1=gcn_width1,
        width2=gcn_width2,
        dropout=gcn_dropout,
        ln_dim_out=gcn_ln_dim_out,
        fc3_out=gcn_fc3_out,
        fc4_out=gcn_fc4_out,
        out_solv=gcn_out_solv,
    ).to(device)
else:
    raise ValueError("use_model must be 'gat' or 'gcn'")

run_one_train(
    model=model,
    train_loader=train_loader,
    test_loader=test_loader,
    device=device,
    epochs=epochs,
    lr=lr,
)
