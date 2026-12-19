"""Training / evaluation loops, transcribed from WFlib/tools/model_utils.py.

Only the loss imports changed (pytorch_metric_learning -> local ``losses``).
"""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity

from .evaluator import measurement
from .losses import SupConLoss, TripletMarginLoss, TripletMarginMiner


def knn_monitor(net, device, memory_data_loader, test_data_loader, num_classes, k=200, t=0.1):
    net.eval()
    feature_bank, feature_labels = [], []
    y_pred, y_true = [], []
    with torch.no_grad():
        for data, target in memory_data_loader:
            feature = net(data.to(device))
            feature = F.normalize(feature, dim=1)
            feature_bank.append(feature)
            feature_labels.append(target)
        feature_bank = torch.cat(feature_bank, dim=0).t().contiguous().to(device)
        feature_labels = torch.cat(feature_labels, dim=0).t().contiguous().to(device)

        for data, target in test_data_loader:
            data, target = data.to(device), target.to(device)
            feature = net(data)
            feature = F.normalize(feature, dim=1)
            pred_labels = knn_predict(feature, feature_bank, feature_labels, num_classes, k, t)
            y_pred.append(pred_labels[:, 0].cpu().numpy())
            y_true.append(target.cpu().numpy())
    y_true = np.concatenate(y_true).flatten()
    y_pred = np.concatenate(y_pred).flatten()
    return y_true, y_pred


def knn_predict(feature, feature_bank, feature_labels, classes, knn_k, knn_t):
    sim_matrix = torch.mm(feature, feature_bank)
    k = min(knn_k, sim_matrix.shape[1])
    sim_weight, sim_indices = sim_matrix.topk(k=k, dim=-1)
    sim_labels = torch.gather(feature_labels.expand(feature.size(0), -1), dim=-1, index=sim_indices)
    sim_weight = (sim_weight / knn_t).exp()

    one_hot_label = torch.zeros(feature.size(0) * k, classes, device=sim_labels.device)
    one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.view(-1, 1), value=1.0)
    pred_scores = torch.sum(
        one_hot_label.view(feature.size(0), -1, classes) * sim_weight.unsqueeze(dim=-1), dim=1
    )
    return pred_scores.argsort(dim=-1, descending=True)


def model_train(
    model,
    optimizer,
    train_iter,
    valid_iter,
    loss_name,
    save_metric,
    eval_metrics,
    train_epochs,
    out_file,
    num_classes,
    num_tabs,
    device,
    lradj,
    verbose=True,
):
    if loss_name in ["CrossEntropyLoss", "BCEWithLogitsLoss", "MultiLabelSoftMarginLoss"]:
        criterion = getattr(torch.nn, loss_name)()
    elif loss_name == "TripletMarginLoss":
        criterion = TripletMarginLoss(margin=0.1)
        miner = TripletMarginMiner(margin=0.1, type_of_triplets="semihard")
    elif loss_name == "SupConLoss":
        criterion = SupConLoss(temperature=0.1)
    elif loss_name == "MultiCrossEntropyLoss":
        criterion = torch.nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Loss function {loss_name} is not matched.")

    if lradj != "None":
        scheduler = getattr(torch.optim.lr_scheduler, lradj)(optimizer, step_size=30, gamma=0.74)

    assert save_metric in eval_metrics, f"save_metric {save_metric} should be included in {eval_metrics}"
    metric_best_value = 0
    best_epoch = 0

    for epoch in range(train_epochs):
        model.train()
        sum_loss = 0
        sum_count = 0
        for cur_data in train_iter:
            cur_X, cur_y = cur_data[0].to(device), cur_data[1].to(device)
            optimizer.zero_grad()
            outs = model(cur_X)

            if loss_name == "TripletMarginLoss":
                hard_pairs = miner(outs, cur_y)
                loss = criterion(outs, cur_y, hard_pairs)
            elif loss_name == "SupConLoss":
                loss = criterion(outs, cur_y)
            elif loss_name == "MultiCrossEntropyLoss":
                loss = 0
                cur_indices = torch.nonzero(cur_y)[:, 1].view(-1, num_tabs)
                for ct in range(num_tabs):
                    loss = loss + criterion(outs[:, ct], cur_indices[:, ct])
            else:
                loss = criterion(outs, cur_y)

            loss.backward()
            optimizer.step()
            sum_loss += loss.item() * outs.shape[0]
            sum_count += outs.shape[0]

        train_loss = round(sum_loss / max(sum_count, 1), 3)
        if verbose:
            print(f"epoch {epoch}: train_loss = {train_loss}")

        if loss_name in ["TripletMarginLoss", "SupConLoss"]:
            valid_true, valid_pred = knn_monitor(model, device, train_iter, valid_iter, num_classes, 10)
        else:
            with torch.no_grad():
                model.eval()
                valid_pred, valid_true = [], []
                for cur_data in valid_iter:
                    cur_X, cur_y = cur_data[0].to(device), cur_data[1].to(device)
                    outs = model(cur_X)
                    if loss_name in ["BCEWithLogitsLoss", "MultiLabelSoftMarginLoss"]:
                        cur_pred = torch.sigmoid(outs)
                    elif loss_name == "MultiCrossEntropyLoss":
                        cur_indices = torch.argmax(outs, dim=-1).cpu()
                        cur_pred = torch.zeros((cur_indices.shape[0], num_classes))
                        for cur_tab in range(cur_indices.shape[1]):
                            cur_pred[torch.arange(cur_pred.shape[0]), cur_indices[:, cur_tab]] += 1
                    else:
                        cur_pred = torch.argsort(outs, dim=1, descending=True)[:, 0]
                    valid_pred.append(cur_pred.cpu().numpy())
                    valid_true.append(cur_y.cpu().numpy())
                valid_pred = np.concatenate(valid_pred)
                valid_true = np.concatenate(valid_true)

        valid_result = measurement(valid_true, valid_pred, eval_metrics, num_tabs)
        if verbose:
            print(f"{epoch}: {valid_result}")

        if valid_result[save_metric] > metric_best_value:
            metric_best_value = valid_result[save_metric]
            best_epoch = epoch
            torch.save(model.state_dict(), out_file)
        if verbose:
            print(f"best epoch {best_epoch}: {save_metric}={metric_best_value}")
        if lradj != "None":
            scheduler.step()
    return best_epoch, metric_best_value


def model_eval(
    model,
    test_iter,
    valid_iter,
    eval_method,
    eval_metrics,
    out_file,
    num_classes,
    ckp_path,
    scenario,
    num_tabs,
    device,
):
    if eval_method == "common":
        with torch.no_grad():
            model.eval()
            y_pred, y_true = [], []
            for cur_data in test_iter:
                cur_X, cur_y = cur_data[0].to(device), cur_data[1].to(device)
                outs = model(cur_X)
                if num_tabs == 1:
                    cur_pred = torch.argsort(outs, dim=1, descending=True)[:, 0]
                else:
                    if len(outs.shape) <= 2:
                        cur_pred = torch.sigmoid(outs)
                    else:
                        cur_indices = torch.argmax(outs, dim=-1).cpu()
                        cur_pred = torch.zeros((cur_indices.shape[0], num_classes))
                        for cur_tab in range(cur_indices.shape[1]):
                            cur_pred[torch.arange(cur_pred.shape[0]), cur_indices[:, cur_tab]] += 1
                y_pred.append(cur_pred.cpu().numpy())
                y_true.append(cur_y.cpu().numpy())
            y_pred = np.concatenate(y_pred)
            y_true = np.concatenate(y_true)
    elif eval_method == "kNN":
        y_true, y_pred = knn_monitor(model, device, valid_iter, test_iter, num_classes, 10)
    elif eval_method == "Holmes":
        open_threshold = 1e-2
        spatial_dist_file = os.path.join(ckp_path, "spatial_distribution.npz")
        assert os.path.exists(
            spatial_dist_file
        ), f"{spatial_dist_file} does not exist, please run spatial_analysis first"
        spatial_data = np.load(spatial_dist_file)
        webs_centroid = spatial_data["centroid"]
        webs_radius = spatial_data["radius"]

        with torch.no_grad():
            model.eval()
            y_pred, y_true = [], []
            for cur_data in test_iter:
                cur_X, cur_y = cur_data[0].to(device), cur_data[1].to(device)
                embs = model(cur_X).cpu().numpy()
                cur_y = cur_y.cpu().numpy()
                all_sims = 1 - cosine_similarity(embs, webs_centroid)
                all_sims -= webs_radius
                outs = np.argmin(all_sims, axis=1)
                if scenario == "Open-world":
                    outs_d = np.min(all_sims, axis=1)
                    open_indices = np.where(outs_d > open_threshold)[0]
                    outs[open_indices] = num_classes - 1
                y_pred.append(outs)
                y_true.append(cur_y)
            y_pred = np.concatenate(y_pred).flatten()
            y_true = np.concatenate(y_true).flatten()
    else:
        raise ValueError(f"Evaluation method {eval_method} is not matched.")

    result = measurement(y_true, y_pred, eval_metrics, num_tabs)
    print(result)
    if out_file is not None:
        os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
        with open(out_file, "w") as fp:
            json.dump(result, fp, indent=4)
    return result


def info_nce_loss(features, batch_size, device):
    labels = torch.cat([torch.arange(batch_size) for _ in range(2)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(device)
    features = F.normalize(features, dim=1)
    similarity_matrix = torch.matmul(features, features.T)
    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)
    logits = torch.cat([positives, negatives], dim=1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device)
    logits = logits / 0.5
    return logits, labels


def pretrian_accuracy(output, target):
    with torch.no_grad():
        batch_size = target.size(0)
        _, pred = output.topk(1, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        correct_k = correct[:1].reshape(-1).float().sum(0, keepdim=True)
        return correct_k.mul_(100.0 / batch_size).cpu().numpy()[0]
