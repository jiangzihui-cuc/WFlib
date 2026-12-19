"""Per-class embedding ball (centroid + MAD radius), shrunk until disjoint."""

import argparse
import os
import sys

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from wflib import models  # noqa: E402
from wflib.tools import data_processor, evaluator  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, default="Undefended")
    parser.add_argument("--model", type=str, required=True, default="Holmes")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--valid_file", type=str, default="valid")
    parser.add_argument("--feature", type=str, default="DIR")
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--save_name", type=str, default="base")
    args = parser.parse_args()

    ckp_path = os.path.join(args.checkpoints, args.dataset, args.model)
    out_file = os.path.join(ckp_path, "spatial_distribution.npz")
    if os.path.exists(out_file):
        print(f"{out_file} has been generated.")
        return

    X, y = data_processor.load_data(
        os.path.join("./datasets", args.dataset, f"{args.valid_file}.npz"),
        args.feature, args.seq_len, 1)
    num_classes = len(np.unique(y))
    model = getattr(models, args.model)(num_classes)
    model.load_state_dict(torch.load(os.path.join(ckp_path, f"{args.save_name}.pth"), map_location="cpu"))
    model.to(args.device).eval()

    loader = data_processor.load_iter(X, y, args.batch_size, False, args.num_workers)
    embs_pool = {web: [] for web in range(num_classes)}
    with torch.no_grad():
        for cur_data in loader:
            cur_X, cur_y = cur_data[0].to(args.device), cur_data[1]
            embs = model(cur_X).cpu().numpy()
            for emb, label in zip(embs, cur_y.numpy()):
                embs_pool[int(label)].append(emb)

    centroid = np.zeros((num_classes, embs.shape[1]))
    radius = np.zeros(num_classes)
    for web in range(num_classes):
        embs_web = np.stack(embs_pool[web])
        centroid[web] = np.mean(embs_web, axis=0)
        sim = cosine_similarity(embs_web, centroid[web].reshape(1, -1)).flatten()
        radius[web] = evaluator.median_absolute_deviation(1 - sim)

    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            d = 1 - cosine_similarity(centroid[i].reshape(1, -1), centroid[j].reshape(1, -1))[0][0]
            if d <= radius[i] + radius[j]:
                diff = radius[i] + radius[j] - d
                denom = radius[i] + radius[j] + 1e-12
                radius[i] -= diff * radius[i] / denom
                radius[j] -= diff * radius[j] / denom

    np.savez(out_file, centroid=centroid, radius=radius)
    print(f"saved {out_file}: centroid={centroid.shape}, radius={radius.shape}")


if __name__ == "__main__":
    main()
