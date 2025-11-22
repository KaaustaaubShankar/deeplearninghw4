import os
import torch
import numpy as np
from datetime import datetime
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from tabulate import tabulate
import matplotlib.pyplot as plt
from classes import load_dataset, GCN_1_Layer, GCN_2_Layer, train, evaluate, test_model
import os

os.makedirs('models', exist_ok=True)
os.makedirs('images', exist_ok=True)

def train_gcn_1_layer_h1(learning_rate=0.01, hidden_dim=128, num_epochs=500, batch_size=16, random_seed=123,
                          dataset=None, train_loader=None, val_loader=None, test_loader=None):
    # Load the dataset with specified parameters if loaders not provided
    if train_loader is None or val_loader is None or test_loader is None or dataset is None:
        dataset, train_loader, val_loader, test_loader = load_dataset(batch_size=batch_size, shuffle=True, random_seed=random_seed)

    # Initialize model
    model = GCN_1_Layer(input_dim=dataset.num_node_features, hidden_dim=hidden_dim, output_dim=dataset.num_classes)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Loss function
    criterion = torch.nn.CrossEntropyLoss()

    # Training and Evaluation Loop (record per-epoch metrics)
    train_losses = []
    train_accuracies = []
    val_accuracies = []
    val_f1s = []
    last_train_loss = None
    for epoch in range(1, num_epochs + 1):
        # Training Step
        last_train_loss = train(model, train_loader, optimizer, criterion)
        train_losses.append(last_train_loss)

        # Evaluate on Training set (for accuracy curve)
        train_preds, train_labels = evaluate(model, train_loader)
        train_acc = accuracy_score(train_labels.numpy(), torch.argmax(train_preds, dim=1).numpy())
        train_accuracies.append(train_acc)

        # Evaluate on Validation set
        val_preds, val_labels = evaluate(model, val_loader)
        val_acc = accuracy_score(val_labels.numpy(), torch.argmax(val_preds, dim=1).numpy())
        val_f1 = f1_score(val_labels.numpy(), torch.argmax(val_preds, dim=1).numpy(), average='macro')
        val_accuracies.append(val_acc)
        val_f1s.append(val_f1)

        # Print results every 10 epochs
        if epoch % 10 == 0:
            print(f'[1-layer] Epoch: {epoch:03d}, Train Loss: {last_train_loss:.4f}, Train Accuracy: {train_acc:.4f}, Val Accuracy: {val_acc:.4f}, Val F1: {val_f1:.4f}')

    # Saving the trained model
    model_fname = f'models/model_GCN_1_Layer_H1_lr{learning_rate}_h{hidden_dim}.pth'
    torch.save(model.state_dict(), model_fname)

    # Evaluate on test set
    test_preds, test_labels = evaluate(model, test_loader)
    test_probs = test_preds.numpy()
    test_labels_np = test_labels.numpy()
    test_pred_labels = torch.argmax(test_preds, dim=1).numpy()
    test_accuracy = accuracy_score(test_labels_np, test_pred_labels)
    test_f1 = f1_score(test_labels_np, test_pred_labels, average='macro')

    # Compute multiclass ROC AUC (one-vs-rest, macro). Binarize labels.
    classes = np.arange(test_probs.shape[1])
    y_test_binarized = label_binarize(test_labels_np, classes=classes)
    try:
        test_auc = float(roc_auc_score(y_test_binarized, test_probs, average='macro', multi_class='ovr'))
    except Exception:
        test_auc = float('nan')

    # Plot accuracy curve (training + validation) and mark every 10 epochs
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    acc_fig = os.path.join('images', f'acc_gcn1_h{hidden_dim}_lr{learning_rate}_{ts}.png')
    plt.figure()
    epochs = list(range(1, len(val_accuracies) + 1))
    plt.plot(epochs, train_accuracies, label='train')
    plt.plot(epochs, val_accuracies, label='val')
    # mark every 20 epochs
    markers_idx = [i for i in range(len(epochs)) if (i+1) % 50 == 0]
    if markers_idx:
        plt.scatter([epochs[i] for i in markers_idx], [train_accuracies[i] for i in markers_idx], color='C0')
        plt.scatter([epochs[i] for i in markers_idx], [val_accuracies[i] for i in markers_idx], color='C1')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Train / Validation Accuracy per Epoch (1-layer)')
    plt.legend()
    plt.grid(True)
    plt.savefig(acc_fig)
    plt.close()

    # Plot ROC curves per class
    roc_fig = os.path.join(
        'images',
        f'roc_gcn1_h{hidden_dim}_lr{learning_rate}_{ts}.png'
    )
    try:
        from sklearn.metrics import roc_curve, auc
        plt.figure(figsize=(8,6))
        for i in range(test_probs.shape[1]):
            fpr, tpr, _ = roc_curve(y_test_binarized[:, i], test_probs[:, i])
            auc_val = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'class {i} (AUC={auc_val:.2f})')
        plt.plot([0,1], [0,1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves (1-layer)')
        plt.legend(loc='best')
        plt.grid(True)
        plt.savefig(roc_fig)
        plt.close()
    except Exception:
        roc_fig = ''

    return {
        'model': 'GCN_1_Layer',
        'hidden_dim': hidden_dim,
        'learning_rate': learning_rate,
        'train_loss': float(last_train_loss) if last_train_loss is not None else float('nan'),
        'val_accuracy': float(val_accuracies[-1]) if val_accuracies else float('nan'),
        'val_f1': float(val_f1s[-1]) if val_f1s else float('nan'),
        'test_accuracy': float(test_accuracy),
        'test_f1': float(test_f1),
        'test_auc': float(test_auc),
        'acc_fig': acc_fig,
        'roc_fig': roc_fig,
        'model_file': model_fname
    }
def train_gcn_2_layer_h1(learning_rate=0.01, hidden_dim=128, num_epochs=500, batch_size=16, random_seed=123,
                          dataset=None, train_loader=None, val_loader=None, test_loader=None):
    # Load the dataset with specified parameters if loaders not provided
    if train_loader is None or val_loader is None or test_loader is None or dataset is None:
        dataset, train_loader, val_loader, test_loader = load_dataset(batch_size=batch_size, shuffle=True, random_seed=random_seed)

    # Initialize model
    model = GCN_2_Layer(input_dim=dataset.num_node_features, hidden_dim=hidden_dim, output_dim=dataset.num_classes)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Loss function
    criterion = torch.nn.CrossEntropyLoss()

    # Training and Evaluation Loop (record per-epoch metrics)
    train_losses = []
    train_accuracies = []
    val_accuracies = []
    val_f1s = []
    last_train_loss = None
    for epoch in range(1, num_epochs + 1):
        # Training Step
        last_train_loss = train(model, train_loader, optimizer, criterion)
        train_losses.append(last_train_loss)

        # Evaluate on Training set (for accuracy curve)
        train_preds, train_labels = evaluate(model, train_loader)
        train_acc = accuracy_score(train_labels.numpy(), torch.argmax(train_preds, dim=1).numpy())
        train_accuracies.append(train_acc)

        # Evaluate on Validation set
        val_preds, val_labels = evaluate(model, val_loader)
        val_acc = accuracy_score(val_labels.numpy(), torch.argmax(val_preds, dim=1).numpy())
        val_f1 = f1_score(val_labels.numpy(), torch.argmax(val_preds, dim=1).numpy(), average='macro')
        val_accuracies.append(val_acc)
        val_f1s.append(val_f1)

        # Print results every 10 epochs
        if epoch % 10 == 0:
            print(f'[2-layer] Epoch: {epoch:03d}, Train Loss: {last_train_loss:.4f}, Train Accuracy: {train_acc:.4f}, Val Accuracy: {val_acc:.4f}, Val F1: {val_f1:.4f}')

    # Saving the trained model
    model_fname = f'models/model_GCN_2_Layer_H1_lr{learning_rate}_h{hidden_dim}.pth'
    torch.save(model.state_dict(), model_fname)

    # Evaluate on test set
    test_preds, test_labels = evaluate(model, test_loader)
    test_probs = test_preds.numpy()
    test_labels_np = test_labels.numpy()
    test_pred_labels = torch.argmax(test_preds, dim=1).numpy()
    test_accuracy = accuracy_score(test_labels_np, test_pred_labels)
    test_f1 = f1_score(test_labels_np, test_pred_labels, average='macro')

    # Compute multiclass ROC AUC
    classes = np.arange(test_probs.shape[1])
    y_test_binarized = label_binarize(test_labels_np, classes=classes)
    try:
        test_auc = float(roc_auc_score(y_test_binarized, test_probs, average='macro', multi_class='ovr'))
    except Exception:
        test_auc = float('nan')

    # Plot accuracy curve (training + validation) and mark every 10 epochs
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    acc_fig = os.path.join('images', f'acc_gcn2_h{hidden_dim}_lr{learning_rate}_{ts}.png')
    plt.figure()
    epochs = list(range(1, len(val_accuracies) + 1))
    plt.plot(epochs, train_accuracies, label='train')
    plt.plot(epochs, val_accuracies, label='val')
    # mark every 10 epochs
    markers_idx = [i for i in range(len(epochs)) if (i+1) % 10 == 0]
    if markers_idx:
        plt.scatter([epochs[i] for i in markers_idx], [train_accuracies[i] for i in markers_idx], color='C0')
        plt.scatter([epochs[i] for i in markers_idx], [val_accuracies[i] for i in markers_idx], color='C1')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Train / Validation Accuracy per Epoch (2-layer)')
    plt.legend()
    plt.grid(True)
    plt.savefig(acc_fig)
    plt.close()

    # Plot ROC curves per class
    roc_fig = os.path.join(
        'images',
        f'roc_gcn2_h{hidden_dim}_lr{learning_rate}_{ts}.png'
    )
    try:
        from sklearn.metrics import roc_curve, auc
        plt.figure(figsize=(8,6))
        for i in range(test_probs.shape[1]):
            fpr, tpr, _ = roc_curve(y_test_binarized[:, i], test_probs[:, i])
            auc_val = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'class {i} (AUC={auc_val:.2f})')
        plt.plot([0,1], [0,1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves (2-layer)')
        plt.legend(loc='best')
        plt.grid(True)
        plt.savefig(roc_fig)
        plt.close()
    except Exception:
        roc_fig = ''

    return {
        'model': 'GCN_2_Layer',
        'hidden_dim': hidden_dim,
        'learning_rate': learning_rate,
        'train_loss': float(last_train_loss) if last_train_loss is not None else float('nan'),
        'val_accuracy': float(val_accuracies[-1]) if val_accuracies else float('nan'),
        'val_f1': float(val_f1s[-1]) if val_f1s else float('nan'),
        'test_accuracy': float(test_accuracy),
        'test_f1': float(test_f1),
        'test_auc': float(test_auc),
        'acc_fig': acc_fig,
        'roc_fig': roc_fig,
        'model_file': model_fname
    }
def run_experiments_problem5(out_dir='results/problem5'):
    os.makedirs(out_dir, exist_ok=True)

    grid = {
        'model_type': ['1-layer', '2-layer'],
        'learning_rate': [0.01, 0.001],
        'hidden_dim': [64, 128]
    }

    rows = []
    for lr in grid['learning_rate']:
        for h in grid['hidden_dim']:
            # Create one dataset split per (lr,hidden) pair so both model types use the same test set
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            print(f'Preparing data for lr={lr} h={h} @ {ts}')
            dataset, train_loader, val_loader, test_loader = load_dataset(batch_size=16, shuffle=True, random_seed=123)

            for model_type in grid['model_type']:
                ts_run = datetime.now().strftime('%Y%m%d_%H%M%S')
                print(f'Running {model_type} lr={lr} h={h} @ {ts_run}')
                if model_type == '1-layer':
                    res = train_gcn_1_layer_h1(learning_rate=lr, hidden_dim=h, num_epochs=500, batch_size=16, random_seed=123,
                                               dataset=dataset, train_loader=train_loader, val_loader=val_loader, test_loader=test_loader)
                else:
                    res = train_gcn_2_layer_h1(learning_rate=lr, hidden_dim=h, num_epochs=500, batch_size=16, random_seed=123,
                                               dataset=dataset, train_loader=train_loader, val_loader=val_loader, test_loader=test_loader)
                row = [ts, res['model'], res['hidden_dim'], res['learning_rate'], res['train_loss'], res['val_accuracy'], res['val_f1'], res['test_accuracy'], res['test_f1'], res.get('test_auc', float('nan')), res.get('acc_fig', ''), res.get('roc_fig', ''), res['model_file']]
                rows.append(row)

    headers = ['timestamp', 'model', 'hidden_dim', 'lr', 'train_loss', 'val_acc', 'val_f1', 'test_acc', 'test_f1', 'test_auc', 'acc_fig', 'roc_fig', 'model_file']
    table_md = tabulate(rows, headers=headers, tablefmt='github', floatfmt='.4f')
    out_fname = os.path.join(out_dir, f'experiment_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.md')
    with open(out_fname, 'w') as f:
        f.write('# Experiment Results\n\n')
        f.write(table_md)

    print(f'Wrote results to {out_fname}')

if __name__ == "__main__":
    run_experiments_problem5()