import torch
import numpy as np
import random
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool, global_max_pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import torch.nn.functional as F


def load_dataset(batch_size=32, shuffle=True, random_seed=42):
    """
    Load a graph dataset from TUDataset and return a DataLoader.

    Parameters:
    - name (str): Name of the dataset to load.
    - batch_size (int): Number of graphs per batch.
    - shuffle (bool): Whether to shuffle the dataset.
    - random_seed (int): Seed for random number generators for reproducibility.

    Returns:
    - DataLoader: A DataLoader for the specified dataset.
    """
    # Set random seeds for reproducibility
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)

    # Load the dataset
    dataset = TUDataset(root='./data/TUDataset', name='ENZYMES', transform=NormalizeFeatures())
    labels = dataset.data.y.numpy()
    train_indices, temp_indices = train_test_split(
        range(len(dataset)), stratify=labels, test_size=0.2, random_state=42
    )
    val_indices, test_indices = train_test_split(
        temp_indices, stratify=[labels[i] for i in temp_indices], test_size=0.5, random_state=42
    )

    train_loader = DataLoader([dataset[i] for i in train_indices], batch_size=32, shuffle=True)
    val_loader = DataLoader([dataset[i] for i in val_indices], batch_size=32, shuffle=False)
    test_loader = DataLoader([dataset[i] for i in test_indices], batch_size=32, shuffle=False)

    return dataset, train_loader, val_loader, test_loader

def train(model, train_loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for data in train_loader:
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for data in loader:
        out = model(data)
        pred = out.softmax(dim=1).detach()
        all_preds.append(pred)
        all_labels.append(data.y)
    return torch.cat(all_preds, dim=0), torch.cat(all_labels, dim=0)

def test_model(model, test_loader):

    test_preds, test_labels = evaluate(model, test_loader)
    test_accuracy = accuracy_score(test_labels.numpy(), torch.argmax(test_preds, dim=1).numpy())
    test_f1 = f1_score(test_labels.numpy(), torch.argmax(test_preds, dim=1).numpy(), average='macro')
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test F1 Score: {test_f1:.4f}")

class GCN_1_Layer(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GCN_1_Layer, self).__init__()
        # Define 1 GCN layer
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim)

        # Final fully connected layer for classification
        self.fc = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # First GCN layer
        x = self.conv1(x, edge_index)
        x = self.bn1(x)  # Batch Normalization
        x = F.relu(x)    # ReLU activation

        # Global max pooling
        x = global_max_pool(x, data.batch)

        # Final classification layer
        x = self.fc(x)
        return F.log_softmax(x, dim=1)

class GCN_2_Layer(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GCN_2_Layer, self).__init__()

        # Two GCN layers
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim)

        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2 = torch.nn.BatchNorm1d(hidden_dim)

        # Final fully connected layer
        self.fc = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # First GCN layer
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)

        # Second GCN layer
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        # Global max pooling over nodes
        x = global_max_pool(x, data.batch)

        # Classification head
        x = self.fc(x)
        return F.log_softmax(x, dim=1)

if __name__ == "__main__":
    # Example usage
    dataset, train_loader, val_loader, test_loader = load_dataset()
