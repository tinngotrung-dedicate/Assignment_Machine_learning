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


class CNN1D(nn.Module):
    def __init__(self, in_channels=9, classes=6, dropout=0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        return self.network(x)


class BiLSTM(nn.Module):
    def __init__(self, in_channels=9, classes=6, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            in_channels,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size * 2, classes))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out.mean(dim=1))


def _fit_model(model, x_train, y_train, x_valid, y_valid, *, seed, lr, weight_decay, batch_size, epochs, patience, device):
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


def _train_fixed_model(model, x, y, *, seed, lr, weight_decay, epochs, device, batch_size):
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


def fit_mlp(x_train, y_train, x_valid, y_valid, *, seed=42, widths=(256, 128, 64), dropout=0.2, lr=1e-3, weight_decay=1e-4, batch_size=128, epochs=100, patience=15, device="cpu"):
    torch.manual_seed(seed)
    model = MLP(x_train.shape[1], widths=widths, dropout=dropout).to(device)
    return _fit_model(model, x_train, y_train, x_valid, y_valid, seed=seed, lr=lr, weight_decay=weight_decay, batch_size=batch_size, epochs=epochs, patience=patience, device=device)


def train_fixed(x, y, *, seed, widths, lr, weight_decay, epochs, device, dropout=0.2, batch_size=128):
    torch.manual_seed(seed)
    model = MLP(x.shape[1], widths=widths, dropout=dropout).to(device)
    return _train_fixed_model(model, x, y, seed=seed, lr=lr, weight_decay=weight_decay, epochs=epochs, device=device, batch_size=batch_size)


def fit_cnn1d(x_train, y_train, x_valid, y_valid, *, seed=42, dropout=0.2, lr=1e-3, weight_decay=1e-4, batch_size=128, epochs=100, patience=15, device="cpu"):
    torch.manual_seed(seed)
    model = CNN1D(in_channels=x_train.shape[1], dropout=dropout).to(device)
    return _fit_model(model, x_train, y_train, x_valid, y_valid, seed=seed, lr=lr, weight_decay=weight_decay, batch_size=batch_size, epochs=epochs, patience=patience, device=device)


def train_fixed_cnn1d(x, y, *, seed, lr, weight_decay, epochs, device, dropout=0.2, batch_size=128):
    torch.manual_seed(seed)
    model = CNN1D(in_channels=x.shape[1], dropout=dropout).to(device)
    return _train_fixed_model(model, x, y, seed=seed, lr=lr, weight_decay=weight_decay, epochs=epochs, device=device, batch_size=batch_size)


def fit_bilstm(x_train, y_train, x_valid, y_valid, *, seed=42, dropout=0.2, lr=1e-3, weight_decay=1e-4, batch_size=128, epochs=100, patience=15, device="cpu"):
    torch.manual_seed(seed)
    model = BiLSTM(in_channels=x_train.shape[2], dropout=dropout).to(device)
    return _fit_model(model, x_train, y_train, x_valid, y_valid, seed=seed, lr=lr, weight_decay=weight_decay, batch_size=batch_size, epochs=epochs, patience=patience, device=device)


def train_fixed_bilstm(x, y, *, seed, lr, weight_decay, epochs, device, dropout=0.2, batch_size=128):
    torch.manual_seed(seed)
    model = BiLSTM(in_channels=x.shape[2], dropout=dropout).to(device)
    return _train_fixed_model(model, x, y, seed=seed, lr=lr, weight_decay=weight_decay, epochs=epochs, device=device, batch_size=batch_size)


def transform_fold(x_train, x_valid, representation):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_train)
    train, valid = scaler.transform(x_train), scaler.transform(x_valid)
    if representation == "R3":
        pca = PCA(n_components=64, random_state=42).fit(train)
        train, valid = pca.transform(train), pca.transform(valid)
    return train.astype(np.float32), valid.astype(np.float32), scaler
