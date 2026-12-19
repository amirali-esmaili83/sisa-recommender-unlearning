import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import (
    build_id_mappings,
    calculate_statistics,
    index_interactions,
    load_ratings,
    split_data,
)
from src.model import MatrixFactorization


def build_train_loader(indexed_train_data, batch_size):
    user_indices = torch.tensor([row[0] for row in indexed_train_data], dtype=torch.long)
    movie_indices = torch.tensor([row[1] for row in indexed_train_data], dtype=torch.long)
    ratings = torch.tensor([row[2] for row in indexed_train_data], dtype=torch.float32)
    dataset = TensorDataset(user_indices, movie_indices, ratings)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )


def train_one_batch(model, batch, optimizer, criterion):
    """Measure loss on the same batch before and after one update."""
    user_batch, movie_batch, rating_batch = batch
    optimizer.zero_grad()
    predictions = model(user_batch, movie_batch)
    loss_before = criterion(predictions, rating_batch)
    loss_before.backward()
    optimizer.step()

    with torch.no_grad():
        new_predictions = model(user_batch, movie_batch)
        loss_after = criterion(new_predictions, rating_batch)

    return predictions.detach(), loss_before.item(), loss_after.item()


def print_diagnostics(loader, batch, model, predictions):
    dataset = loader.dataset
    for label, tensor in zip(("User indices", "Movie indices", "Ratings"), dataset.tensors):
        print(f"{label}:", tensor.shape, tensor.dtype)
    print("Train dataset length:", len(dataset))
    print("First sample in train dataset:", dataset[0])
    print("Number of batches:", len(loader))
    for label, tensor in zip(("User", "Movie", "Ratings"), batch):
        print(f"{label} batch:", tensor.shape)
    print("Predictions shape:", predictions.shape)
    print("Predictions device:", predictions.device)
    print("User gradients:", model.user_embedding.weight.grad.shape)
    print("Movie gradients:", model.movie_embedding.weight.grad.shape)


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    return config


def main(config_path="configs/config.yaml"):
    config = load_config(config_path)

    seed = config["experiment"]["seed"]
    dataset_path = config["data"]["dataset_path"]
    embedding_dim = config["model"]["embedding_dim"]
    batch_size = config["training"]["batch_size"]
    learning_rate = config["training"]["learning_rate"]
    epochs = config["training"]["epochs"]
    num_shards = config["sisa"]["num_shards"]
    num_slices = config["sisa"]["num_slices"]

    print("Seed:", seed)
    print("Embedding dimension:", embedding_dim)
    print("Batch size:", batch_size)
    print("Learning rate:", learning_rate)
    print("Epochs:", epochs)
    print("Number of shards:", num_shards)
    print("Number of slices:", num_slices)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    user_interactions = load_ratings(dataset_path)
    for label, value in calculate_statistics(user_interactions).items():
        print(f"{label}:", value)
    if not user_interactions:
        return

    train_data, _, _ = split_data(user_interactions)
    user_to_index, movie_to_index = build_id_mappings(train_data)
    indexed_train_data = index_interactions(train_data, user_to_index, movie_to_index)
    train_loader = build_train_loader(indexed_train_data, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = tuple(tensor.to(device) for tensor in next(iter(train_loader)))
    model = MatrixFactorization(
        num_users=len(user_to_index),
        num_movies=len(movie_to_index),
        embedding_dim=embedding_dim,
    ).to(device)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    predictions, loss_before, loss_after = train_one_batch(model, batch, optimizer, criterion)
    print("Device:", device)
    print_diagnostics(train_loader, batch, model, predictions)
    print("Loss before optimization:", loss_before)
    print("Loss after optimization:", loss_after)


if __name__ == "__main__":
    main()
