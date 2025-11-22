import os
import re
import torch
from classes import load_dataset, GCN_1_Layer, GCN_2_Layer, test_model as classes_test_model


def test_model(model_path=None, batch_size=32, random_seed=123, device=None):
    """Load a saved model and run test predictions.

    If `model_path` is None, picks the latest `.pth` file in `./models`.
    This function is programmatic (no CLI required) so it can be imported and called.
    """

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load dataset (use same random seed as training to be consistent)
    dataset, train_loader, val_loader, test_loader = load_dataset(batch_size=batch_size, shuffle=False, random_seed=random_seed)

    # Infer model type and hidden dim from filename
    fname = os.path.basename(model_path)
    hidden_dim = 128
    m = re.search(r'_h(\d+)', fname)
    if m:
        hidden_dim = int(m.group(1))

    if 'GCN_1_Layer' in fname or 'gcn_1_layer' in fname.lower():
        model = GCN_1_Layer(input_dim=dataset.num_node_features, hidden_dim=hidden_dim, output_dim=dataset.num_classes)
    elif 'GCN_2_Layer' in fname or 'gcn_2_layer' in fname.lower():
        model = GCN_2_Layer(input_dim=dataset.num_node_features, hidden_dim=hidden_dim, output_dim=dataset.num_classes)
    else:
        raise ValueError('Unable to infer model architecture from filename. Include "GCN_1_Layer" or "GCN_2_Layer" in the model filename.')

    # Load state dict and map to device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)

    state = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state)
    model.to(device)

    # Run evaluation / predictions using the helper in classes
    print(f"Loaded model '{fname}' -> running on test set (device={device})")
    classes_test_model(model, test_loader)


def main():
    test_model('models/model_GCN_2_Layer_H1_lr0.001_h128.pth')


if __name__ == "__main__":
    main()