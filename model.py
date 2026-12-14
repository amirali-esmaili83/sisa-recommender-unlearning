from torch import nn


class MatrixFactorization(nn.Module):
    """Predict each rating from the dot product of user and movie embeddings."""

    def __init__(self, num_users, num_movies, embedding_dim):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies, embedding_dim)

        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.movie_embedding.weight, mean=0.0, std=0.1)

    def forward(self, user_indices, movie_indices):
        user_vectors = self.user_embedding(user_indices)
        movie_vectors = self.movie_embedding(movie_indices)
        return (user_vectors * movie_vectors).sum(dim=1)
