import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
from rdkit.Chem import rdMolDescriptors

from torch.utils.data import random_split, Subset, ConcatDataset
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GATConv, GCNConv, global_max_pool as gmp

from creat_graph import creat_graph_data


RDLogger.DisableLog("rdApp.*")


def standardize_smi(smiles, basicClean=True, clearCharge=True, clearFrag=True, canonTautomer=True, isomeric=False):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        if basicClean:
            mol = rdMolStandardize.Cleanup(mol)
        if clearFrag:
            mol = rdMolStandardize.FragmentParent(mol)
        if clearCharge:
            mol = rdMolStandardize.Uncharger().uncharge(mol)
        if canonTautomer:
            mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=isomeric)
    except Exception:
        return None


def H_Bond(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    hbd = rdMolDescriptors.CalcNumLipinskiHBD(mol)
    hba = rdMolDescriptors.CalcNumLipinskiHBA(mol)
    return [hba, hbd]


class MoleculeSolventDataset(torch.utils.data.Dataset):
    def __init__(self, graph_data, solvent_tensors, labels):
        self.graph_data = graph_data
        self.solvent_tensors = solvent_tensors
        self.labels = labels

    def __len__(self):
        return len(self.graph_data)

    def __getitem__(self, idx):
        return self.graph_data[idx], self.solvent_tensors[idx], self.labels[idx]


class GATNet(nn.Module):
    def __init__(self, num_features_xd, hidden_dim, heads, output_dim, dropout, ln_dim_out, fc3_out, fc4_out, out_solv):
        super().__init__()
        self.gat1 = GATConv(num_features_xd, hidden_dim, heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim * heads, dropout=dropout)
        self.gat3 = GATConv(hidden_dim * heads, output_dim, dropout=dropout)

        self.bn1 = nn.BatchNorm1d(hidden_dim * heads)
        self.bn2 = nn.BatchNorm1d(hidden_dim * heads)
        self.bn3 = nn.BatchNorm1d(output_dim)

        self.fc_graph = nn.Linear(output_dim, ln_dim_out)
        self.fc_solv = nn.Linear(7, out_solv)

        self.fc3 = nn.Linear(out_solv + ln_dim_out, fc3_out)
        self.fc4 = nn.Linear(fc3_out, fc4_out)
        self.out = nn.Linear(fc4_out, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph_data, solvent_tensor):
        x, edge_index, batch = graph_data.x, graph_data.edge_index, graph_data.batch

        x = self.relu(self.gat1(x, edge_index))
        x = self.bn1(x)
        x = self.relu(self.gat2(x, edge_index))
        x = self.bn2(x)
        x = self.relu(self.gat3(x, edge_index))
        x = self.bn3(x)

        h = gmp(x, batch)
        graph_out = self.relu(self.fc_graph(h))

        solvent_out = self.relu(self.fc_solv(solvent_tensor))

        combined = torch.cat([graph_out, solvent_out], dim=1)
        combined = self.relu(self.fc3(combined))
        combined = self.relu(self.fc4(combined))
        combined = self.dropout(combined)

        return self.out(combined)


class GCNNet(nn.Module):
    def __init__(self, hidden_dim, num1, num2, dropout, ln_dim_out, fc3_out, fc4_out, out_solv):
        super().__init__()
        self.gcn1 = GCNConv(8, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim * num1)
        self.gcn3 = GCNConv(hidden_dim * num1, hidden_dim * num2)

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim * num1)
        self.bn3 = nn.BatchNorm1d(hidden_dim * num2)

        self.fc_graph = nn.Linear(hidden_dim * num2, ln_dim_out)
        self.fc_solv = nn.Linear(7, out_solv)

        self.fc3 = nn.Linear(out_solv + ln_dim_out, fc3_out)
        self.fc4 = nn.Linear(fc3_out, fc4_out)
        self.out = nn.Linear(fc4_out, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph_data, solvent_tensor):
        x, edge_index, batch = graph_data.x, graph_data.edge_index, graph_data.batch

        x = self.relu(self.gcn1(x, edge_index))
        x = self.bn1(x)
        x = self.relu(self.gcn2(x, edge_index))
        x = self.bn2(x)
        x = self.relu(self.gcn3(x, edge_index))
        x = self.bn3(x)

        h = gmp(x, batch)
        graph_out = self.relu(self.fc_graph(h))

        solvent_out = self.relu(self.fc_solv(solvent_tensor))

        combined = torch.cat([graph_out, solvent_out], dim=1)
        combined = self.relu(self.fc3(combined))
        combined = self.relu(combined)
        combined = self.relu(self.fc4(combined))
        combined = self.dropout(combined)

        return self.out(combined)


def load_partial_pretrained(model, ckpt_path):
    state = torch.load(ckpt_path, map_location="cpu")
    model_dict = model.state_dict()
    if isinstance(state, dict) and all(isinstance(k, str) for k in state.keys()):
        pretrained_dict = {k: v for k, v in state.items() if k in model_dict and model_dict[k].shape == v.shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        return model
    return model


def train_and_eval(model, train_loader, test_loader, device, epochs, optimizer, loss_fn):
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    for epoch in range(epochs):
        model.train()
        tr_y, tr_p = [], []

        for g, s, y in train_loader:
            g = g.to(device)
            s = s.to(device)
            y = y.view(-1, 1).to(device)

            p = model(g, s)
            loss = loss_fn(p, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            tr_y.extend(y.detach().cpu().view(-1).tolist())
            tr_p.extend(p.detach().cpu().view(-1).tolist())

        model.eval()
        te_y, te_p = [], []
        with torch.no_grad():
            for g, s, y in test_loader:
                g = g.to(device)
                s = s.to(device)
                y = y.view(-1, 1).to(device)

                p = model(g, s)

                te_y.extend(y.detach().cpu().view(-1).tolist())
                te_p.extend(p.detach().cpu().view(-1).tolist())

        tr_mse = mean_squared_error(tr_y, tr_p)
        te_mse = mean_squared_error(te_y, te_p)
        tr_r2 = r2_score(tr_y, tr_p)
        te_r2 = r2_score(te_y, te_p)
        tr_mae = mean_absolute_error(tr_y, tr_p)
        te_mae = mean_absolute_error(te_y, te_p)

        print(epoch + 1, tr_mse, te_mse, tr_r2, te_r2, tr_mae, te_mae)


csv_path = "wavelength.csv"
smiles_col = "SMILES"
solvent_smiles_col = "solvent(SMILES)"
label_col = "emission"

train_ratio = 0.8
use_test_subset_ratio = 0.3

batch_size = batch_size
epochs = epochs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv(csv_path)
solvent_feature_cols = df.columns[3:].tolist()

tensor_list = []
labels = []
mol_list = []

for _, row in df.iterrows():
    smi = row[smiles_col]
    sol_smi = row[solvent_smiles_col]

    smi = standardize_smi(smi)
    if smi is None:
        continue

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        continue

    props = row[solvent_feature_cols].values.tolist()
    hb = H_Bond(sol_smi)
    if hb is None:
        continue

    full_props = props + hb

    tensor_list.append(torch.tensor(full_props, dtype=torch.float))
    labels.append(torch.tensor(float(row[label_col]), dtype=torch.float))
    mol_list.append(mol)

graph_pack = creat_graph_data(mol_list)
graph_list = graph_pack[0] if isinstance(graph_pack, tuple) else graph_pack

n = min(len(graph_list), len(tensor_list), len(labels))
graph_list = graph_list[:n]
tensor_list = tensor_list[:n]
labels = labels[:n]

graphs = [Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr) for g in graph_list]
dataset = MoleculeSolventDataset(graphs, tensor_list, labels)

train_size = int(train_ratio * len(dataset))
test_size = len(dataset) - train_size
train_data, test_data = random_split(dataset, [train_size, test_size])

num_test_subset = int(use_test_subset_ratio * len(test_data))
test_subset_indices = torch.randperm(len(test_data))[:num_test_subset]
train_data = ConcatDataset([train_data, Subset(test_data, test_subset_indices)])

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)


run_models = run_models
loss_fn = nn.MSELoss()


if "gat" in run_models:
    pretrained_ckpt_gat = pretrained_ckpt_gat

    lr_gat = lr_gat
    dropout_gat = dropout_gat
    ln_dim_out_gat = ln_dim_out_gat
    fc3_out_gat = fc3_out_gat
    fc4_out_gat = fc4_out_gat
    out_solv_gat = out_solv_gat
    num_features_xd_gat = num_features_xd_gat
    heads_gat = heads_gat
    output_dim_gat = output_dim_gat
    hidden_dim_gat = hidden_dim_gat

    gat = GATNet(
        num_features_xd=num_features_xd_gat,
        hidden_dim=hidden_dim_gat,
        heads=heads_gat,
        output_dim=output_dim_gat,
        dropout=dropout_gat,
        ln_dim_out=ln_dim_out_gat,
        fc3_out=fc3_out_gat,
        fc4_out=fc4_out_gat,
        out_solv=out_solv_gat,
    ).to(device)

    gat = load_partial_pretrained(gat, pretrained_ckpt_gat)
    opt = torch.optim.Adam(gat.parameters(), lr=lr_gat)

    train_and_eval(gat, train_loader, test_loader, device, epochs, opt, loss_fn)


if "gcn" in run_models:
    pretrained_ckpt_gcn = pretrained_ckpt_gcn

    lr_gcn = lr_gcn
    dropout_gcn = dropout_gcn
    ln_dim_out_gcn = ln_dim_out_gcn
    fc3_out_gcn = fc3_out_gcn
    fc4_out_gcn = fc4_out_gcn
    out_solv_gcn = out_solv_gcn
    hidden_dim_gcn = hidden_dim_gcn
    num1_gcn = num1_gcn
    num2_gcn = num2_gcn

    gcn = GCNNet(
        hidden_dim=hidden_dim_gcn,
        num1=num1_gcn,
        num2=num2_gcn,
        dropout=dropout_gcn,
        ln_dim_out=ln_dim_out_gcn,
        fc3_out=fc3_out_gcn,
        fc4_out=fc4_out_gcn,
        out_solv=out_solv_gcn,
    ).to(device)

    gcn = load_partial_pretrained(gcn, pretrained_ckpt_gcn)
    opt = torch.optim.Adam(gcn.parameters(), lr=lr_gcn)

    train_and_eval(gcn, train_loader, test_loader, device, epochs, opt, loss_fn)
