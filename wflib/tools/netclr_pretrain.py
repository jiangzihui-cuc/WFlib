"""SimCLR-style pretraining loop (upstream file, with device made explicit)."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data.dataset import Dataset

from ._tqdm import tqdm


def cal_accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


class NetCLR(object):
    def __init__(self, **args):
        self.model = args["model"]
        self.optimizer = args["optimizer"]
        self.scheduler = args["scheduler"]
        self.fp16_precision = args.get("fp16_precision", False)
        self.num_epoches = args["num_epoches"]
        self.batch_size = args["batch_size"]
        self.temperature = args["temperature"]
        self.out_file = args["out_file"]
        self.device = args.get("device", "cpu")
        self.n_views = 2
        self.criterion = torch.nn.CrossEntropyLoss().to(self.device)
        self.log_every_n_step = 100

    def info_nce_loss(self, features):
        labels = torch.cat([torch.arange(self.batch_size) for _ in range(self.n_views)], dim=0)
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(self.device)
        features = F.normalize(features, dim=1)
        similarity_matrix = torch.matmul(features, features.T)
        mask = torch.eye(labels.shape[0], dtype=torch.bool).to(self.device)
        labels = labels[~mask].view(labels.shape[0], -1)
        similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
        positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
        negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)
        logits = torch.cat([positives, negatives], dim=1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(self.device)
        return logits / self.temperature, labels

    def train(self, train_loader):
        print(f"Start SimCLR training for {self.num_epoches} epochs")
        for epoch_counter in range(self.num_epoches):
            with tqdm(train_loader, unit="batch") as tepoch:
                for data, _ in tepoch:
                    self.model.train()
                    data = torch.cat(data, dim=0)
                    data = data.view(data.size(0), 1, data.size(1)).float().to(self.device)
                    features = self.model(data)
                    logits, labels = self.info_nce_loss(features)
                    loss = self.criterion(logits, labels)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                print(f"epoch {epoch_counter}: loss={loss.item():.4f}")
            if epoch_counter >= 10:
                self.scheduler.step()
        torch.save(self.model.state_dict(), self.out_file)
        print("saved:", self.out_file)


class PreTrainData(Dataset):
    def __init__(self, x_train, y_train, augmentor, n_views):
        self.x = x_train
        self.y = y_train
        self.augmentor = augmentor
        self.n_views = n_views

    def __getitem__(self, index):
        return [self.augmentor.augment(self.x[index]) for _ in range(self.n_views)], self.y[index]

    def __len__(self):
        return len(self.x)
