import pickle
import random
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import DataLoader
from torch_geometric.nn import GCNConv, GATConv, global_max_pool
from torch_geometric.nn import MLP

from pytorch_metric_learning.losses import NTXentLoss


def load_graph_list(pkl_path):
    with open(pkl_path, "rb") as f:
        data_list = pickle.load(f)

    kept = []
    for g in data_list:
        x = g.x
        if not torch.isfinite(x).all():
            continue
        kept.append(g)
    return kept


def split_list(full_list, train_ratio, shuffle=True):
    data = list(full_list)
    if shuffle:
        random.shuffle(data)
    n_total = len(data)
    n_train = int(n_total * train_ratio)
    return data[:n_train], data[n_train:]


def node_mask_two_views(data, mask_ratio):
    g_i = deepcopy(data)
    g_j = deepcopy(data)

    n = int(g_i.x.size(0))
    k = max(1, int(n * mask_ratio))

    idx_i = torch.tensor(random.sample(range(n), k), device=g_i.x.device)
    idx_j = torch.tensor(random.sample(range(n), k), device=g_j.x.device)

    g_i.x[idx_i] = 0
    g_j.x[idx_j] = 0

    if hasattr(data, "batch"):
        g_i.batch = data.batch
        g_j.batch = data.batch

    return g_i, g_j


class GCNContrast(nn.Module):
    def __init__(self, hidden_dim, width1, width2, dropout):
        super().__init__()
        self.conv1 = GCNConv(8, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim * width1)
        self.conv3 = GCNConv(hidden_dim * width1, hidden_dim * width2)

        proj_in = hidden_dim * width2
        self.projector = nn.Sequential(
            nn.Linear(proj_in, proj_in),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(proj_in, proj_in),
        )

    def encode(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        h = global_max_pool(x, batch)
        z = self.projector(h)
        return z

    def forward(self, data, mask_ratio):
        g_i, g_j = node_mask_two_views(data, mask_ratio)
        z_i = self.encode(g_i.x, g_i.edge_index, g_i.batch)
        z_j = self.encode(g_j.x, g_j.edge_index, g_j.batch)
        return z_i, z_j


class GATContrast(nn.Module):
    def __init__(self, hidden_dim, heads, output_dim, dropout, feat_dropout, emb_dim):
        super().__init__()
        self.gat1 = GATConv(8, hidden_dim, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim * heads, dropout=dropout)
        self.gat3 = GATConv(hidden_dim * heads, output_dim, dropout=dropout)

        self.fc1 = nn.Linear(output_dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.mlp = MLP([512, 128, emb_dim])

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.feat_dropout = feat_dropout

    def encode(self, x, edge_index, batch):
        x = F.dropout(x, p=self.feat_dropout, training=self.training)
        x = F.relu(self.gat1(x, edge_index))

        x = F.dropout(x, p=self.feat_dropout, training=self.training)
        x = self.gat2(x, edge_index)
        x = self.relu(x)

        x = F.relu(self.gat3(x, edge_index))

        h = global_max_pool(x, batch)

        x = self.fc1(h)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)

        z = self.mlp(x)
        return z

    def forward(self, data, mask_ratio):
        g_i, g_j = node_mask_two_views(data, mask_ratio)
        z_i = self.encode(g_i.x, g_i.edge_index, g_i.batch)
        z_j = self.encode(g_j.x, g_j.edge_index, g_j.batch)
        return z_i, z_j


def contrastive_loss(model, batch, loss_fn, mask_ratio, normalize=True):
    z_i, z_j = model(batch, mask_ratio)
    emb = torch.cat([z_i, z_j], dim=0)
    if normalize:
        emb = F.normalize(emb, dim=1)

    bsz = z_i.size(0)
    idx = torch.arange(bsz, device=emb.device)
    labels = torch.cat([idx, idx], dim=0)

    return loss_fn(emb, labels)


def train_one_epoch(model, loader, optimizer, loss_fn, device, mask_ratio, normalize=True):
    model.train()
    total = 0.0
    n_graph = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        loss = contrastive_loss(
            model=model,
            batch=batch,
            loss_fn=loss_fn,
            mask_ratio=mask_ratio,
            normalize=normalize,
        )

        loss.backward()
        optimizer.step()

        total += float(loss.item()) * int(batch.num_graphs)
        n_graph += int(batch.num_graphs)

    return total / max(1, n_graph)


def eval_one_epoch(model, loader, loss_fn, device, mask_ratio, normalize=True):
    model.eval()
    total = 0.0
    n_graph = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            loss = contrastive_loss(
                model=model,
                batch=batch,
                loss_fn=loss_fn,
                mask_ratio=mask_ratio,
                normalize=normalize,
            )

            total += float(loss.item()) * int(batch.num_graphs)
            n_graph += int(batch.num_graphs)

    return total / max(1, n_graph)


def build_model(model_name, hidden_dim, width1, width2, heads, dropout, feat_dropout, output_dim, emb_dim, device):
    if model_name == "gcn":
        return GCNContrast(hidden_dim=hidden_dim, width1=width1, width2=width2, dropout=dropout).to(device)
    if model_name == "gat":
        return GATContrast(
            hidden_dim=hidden_dim,
            heads=heads,
            output_dim=output_dim,
            dropout=dropout,
            feat_dropout=feat_dropout,
            emb_dim=emb_dim,
        ).to(device)
    raise ValueError("model_name must be 'gcn' or 'gat'")


pkl_path = pkl_path
train_ratio = train_ratio
batch_size = batch_size
epochs = epochs
lr = lr
temperature = temperature
mask_ratio = mask_ratio

model_name = model_name

hidden_dim = hidden_dim
width1 = width1
width2 = width2

heads = heads
output_dim = output_dim
emb_dim = emb_dim

dropout = dropout
feat_dropout = feat_dropout
normalize = normalize

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

graphs = load_graph_list(pkl_path=pkl_path)
train_set, test_set = split_list(full_list=graphs, train_ratio=train_ratio, shuffle=True)

train_loader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_set, batch_size=batch_size, shuffle=False)

model = build_model(
    model_name=model_name,
    hidden_dim=hidden_dim,
    width1=width1,
    width2=width2,
    heads=heads,
    dropout=dropout,
    feat_dropout=feat_dropout,
    output_dim=output_dim,
    emb_dim=emb_dim,
    device=device,
)

optimizer = torch.optim.Adam(model.parameters(), lr=lr)
loss_fn = NTXentLoss(temperature=temperature)

for epoch in range(epochs):
    train_loss = train_one_epoch(
        model=model,
        loader=train_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        mask_ratio=mask_ratio,
        normalize=normalize,
    )
    test_loss = eval_one_epoch(
        model=model,
        loader=test_loader,
        loss_fn=loss_fn,
        device=device,
        mask_ratio=mask_ratio,
        normalize=normalize,
    )
    print(epoch, train_loss, test_loss)
