import argparse
import torch
from metrics import extract, cluster
from Network import Network
from dataloader import MATKind


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="全量聚类评价，兼容旧 state_dict")
    parser.add_argument("--dataset", default="Dermatology")
    parser.add_argument("--seed", default=10, type=int)
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval_batch", type=int, default=0)
    parser.add_argument("--n_init", type=int, default=0)
    args = parser.parse_args()
    dataset = MATKind(args.dataset, args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Network(dataset.num_views, dataset.get_dims(),
                    state["consistency_layers.0.weight"].size(1),
                    state["consistency_layers.2.weight"].size(0))
    model.load_state_dict(state)
    features = extract(model.to(device), device, dataset, args.eval_batch or len(dataset))
    for name, feature in features.items():
        nmi, ari, acc, pur = cluster(feature, dataset, args.seed, args.n_init)
        print(f"{name}: ACC={acc:.6f} NMI={nmi:.6f} ARI={ari:.6f} PUR={pur:.6f}")
