import argparse
import os
import h5py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam

from network3d_torch import SRCNN3D


class H5Dataset(Dataset):
    def __init__(self, filepath: str):
        self.filepath = filepath
        self._file = None
        self._data = None
        self._label = None
        self._length = None

    def _ensure_open(self):
        if self._file is None:
            self._file = h5py.File(self.filepath, 'r')
            self._data = self._file['data']
            self._label = self._file['label']
            self._length = self._data.shape[0]

    def __len__(self):
        self._ensure_open()
        return self._length

    def __getitem__(self, idx: int):
        self._ensure_open()
        x = self._data[idx]
        y = self._label[idx]
        x = torch.tensor(x, dtype=torch.float32).permute(3, 2, 0, 1)
        y = torch.tensor(y, dtype=torch.float32).permute(3, 2, 0, 1)
        return x, y

    def __del__(self):
        if self._file is not None:
            self._file.close()


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SRCNN3D(in_channels=1).to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    dataset = H5Dataset(args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())

    os.makedirs(args.save, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        avg_loss = total_loss / len(dataset)
        print(f'Epoch {epoch}/{args.epochs} | Loss: {avg_loss:.6f}')

        if epoch % args.save_interval == 0 or epoch == args.epochs:
            save_path = os.path.join(args.save, f'model_epoch_{epoch}.pt')
            torch.save(model.state_dict(), save_path)
            print(f'Saved {save_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train SRCNN3D in PyTorch')
    parser.add_argument('--data', default='data_process/pa_train_3d_all_data.h5', type=str, help='HDF5 training file')
    parser.add_argument('--save', default='save_torch', type=str, help='Checkpoint directory')
    parser.add_argument('--epochs', default=200, type=int, help='Number of epochs')
    parser.add_argument('--batch-size', default=16, type=int, help='Batch size')
    parser.add_argument('--lr', default=5e-5, type=float, help='Learning rate')
    parser.add_argument('--save-interval', default=10, type=int, help='Save model every N epochs')
    args = parser.parse_args()
    train(args)
