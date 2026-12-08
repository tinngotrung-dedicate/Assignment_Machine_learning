import copy

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    def __init__(self, input_size, classes=6, widths=(256, 128, 64), dropout=0.2):
        super().__init__()
        layers, previous = [], input_size
        for width in widths:
            layers.extend((nn.Linear(previous, width), nn.ReLU(), nn.Dropout(dropout)))
            previous = width
        layers.append(nn.Linear(previous, classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def fit_mlp(x_train, y_train, x_valid, y_valid, *, seed=42, widths=(256, 128, 64), dropout=0.2, lr=1e-3, weight_decay=1e-4, batch_size=128, epochs=100, patience=15, device="cpu"):
    torch.manual_seed(seed)
    model = MLP(x_train.shape[1], widths=widths, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    train = DataLoader(TensorDataset(torch.as_tensor(x_train, dtype=torch.float32), torch.as_tensor(y_train, dtype=torch.long)), batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    xv = torch.as_tensor(x_valid, dtype=torch.float32, device=device)
    best, best_f1, best_epoch, stale = None, -1.0, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train:
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(xb.to(device)), yb.to(device)).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(xv).argmax(1).cpu().numpy()
        score = f1_score(y_valid, pred, average="macro")
        if score > best_f1:
            best_f1, best, best_epoch, stale = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best)
    return model, best_f1, best_epoch


def train_fixed(x, y, *, seed, widths, lr, weight_decay, epochs, device, dropout=0.2, batch_size=128):
    torch.manual_seed(seed)
    model = MLP(x.shape[1], widths=widths, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)), batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(xb.to(device)), yb.to(device)).backward()
            optimizer.step()
    return model


def transform_fold(x_train, x_valid, representation):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_train)
    train, valid = scaler.transform(x_train), scaler.transform(x_valid)
    if representation == "R3":
        pca = PCA(n_components=64, random_state=42).fit(train)
        train, valid = pca.transform(train), pca.transform(valid)
    return train.astype(np.float32), valid.astype(np.float32), scaler
