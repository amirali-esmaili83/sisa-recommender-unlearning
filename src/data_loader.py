import math


def parse_rating_line(line: str):
    parts = line.split("::")
    user_id = int(parts[0])
    movie_id = int(parts[1])
    rating = int(parts[2])
    timestamp = int(parts[3])
    return user_id, movie_id, rating, timestamp


def load_ratings(file_path):
    user_interactions = {}
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            interaction = parse_rating_line(line)
            user_id = interaction[0]
            if user_id not in user_interactions:
                user_interactions[user_id] = []
            user_interactions[user_id].append(interaction)
    return user_interactions


def calculate_statistics(user_interactions):
    movie_ids = set()
    rating_counts = {rating: 0 for rating in range(1, 6)}
    observed_pairs = 0

    for interactions in user_interactions.values():
        # Repeated ratings by one user occupy a single matrix cell per movie.
        user_movies = set()
        for _, movie_id, rating, _ in interactions:
            user_movies.add(movie_id)
            rating_counts[rating] += 1
        movie_ids.update(user_movies)
        observed_pairs += len(user_movies)

    total_cells = len(user_interactions) * len(movie_ids)
    sparsity_percent = None
    if total_cells:
        sparsity_percent = 100 * (total_cells - observed_pairs) / total_cells

    return {
        "Interactions": sum(len(rows) for rows in user_interactions.values()),
        "Unique users": len(user_interactions),
        "Unique movies": len(movie_ids),
        "Rating distribution": rating_counts,
        "Total ratings": sum(rating_counts.values()),
        "Sparsity (%)": sparsity_percent,
    }


def split_data(user_interactions):
    """Hold out the last two ratings per user, breaking timestamp ties by movie ID."""
    train_data = []
    validation_data = []
    test_data = []
    for user_id, interactions in user_interactions.items():
        if len(interactions) < 3:
            raise ValueError(f"User {user_id} needs at least 3 ratings for this split.")
        ordered = sorted(interactions, key=lambda row: (row[3], row[1]))
        train_data.extend(ordered[:-2])
        validation_data.append(ordered[-2])
        test_data.append(ordered[-1])
    return train_data, validation_data, test_data


def build_id_mappings(train_data):
    user_ids = sorted({row[0] for row in train_data})
    movie_ids = sorted({row[1] for row in train_data})
    user_to_index = {user_id: index for index, user_id in enumerate(user_ids)}
    movie_to_index = {movie_id: index for index, movie_id in enumerate(movie_ids)}
    return user_to_index, movie_to_index


def index_interactions(train_data, user_to_index, movie_to_index):
    indexed_train_data = []
    for user_id, movie_id, rating, _ in train_data:
        indexed_train_data.append((user_to_index[user_id], movie_to_index[movie_id], rating))
    return indexed_train_data


def calculate_user_means(train_data):
    user_rating_sums = {}
    user_rating_counts = {}
    for user_id, _, rating, _ in train_data:
        if user_id not in user_rating_sums:
            user_rating_sums[user_id] = 0
            user_rating_counts[user_id] = 0
        user_rating_sums[user_id] += rating
        user_rating_counts[user_id] += 1

    return {
        user_id: total / user_rating_counts[user_id]
        for user_id, total in user_rating_sums.items()
    }


def evaluate_baseline(validation_data, user_mean_ratings):
    if not validation_data:
        return None, None

    squared_error_sum = 0
    absolute_error_sum = 0
    for user_id, _, rating, _ in validation_data:
        error = rating - user_mean_ratings[user_id]
        squared_error_sum += error ** 2
        absolute_error_sum += abs(error)

    rmse = math.sqrt(squared_error_sum / len(validation_data))
    mae = absolute_error_sum / len(validation_data)
    return rmse, mae


def main(file_path="data/ratings.dat"):
    user_interactions = load_ratings(file_path)
    statistics = calculate_statistics(user_interactions)
    for label, value in statistics.items():
        print(f"{label}:", value)
    if not user_interactions:
        return

    train_data, validation_data, test_data = split_data(user_interactions)
    user_to_index, movie_to_index = build_id_mappings(train_data)
    indexed_train_data = index_interactions(train_data, user_to_index, movie_to_index)
    user_mean_ratings = calculate_user_means(train_data)
    validation_rmse, validation_mae = evaluate_baseline(validation_data, user_mean_ratings)

    validation_movie_ids = {row[1] for row in validation_data}
    test_movie_ids = {row[1] for row in test_data}
    train_movie_ids = movie_to_index.keys()

    print("Training data:", len(train_data))
    print("Validation data:", len(validation_data))
    print("Test data:", len(test_data))
    print("Train movies:", len(train_movie_ids))
    print("Validation movies:", len(validation_movie_ids))
    print("Test movies:", len(test_movie_ids))
    print("Unseen validation movies:", len(validation_movie_ids - train_movie_ids))
    print("Unseen test movies:", len(test_movie_ids - train_movie_ids))
    print("Total users:", len(user_mean_ratings))
    print("User 1 mean:", user_mean_ratings.get(1))
    print(f"Validation RMSE: {validation_rmse:.4f}")
    print(f"Validation MAE: {validation_mae:.4f}")
    print("Indexed users:", len(user_to_index))
    print("Max user index:", max(user_to_index.values()))
    print("Indexed movies:", len(movie_to_index))
    print("Max movie index:", max(movie_to_index.values()))
    print("Indexed interactions:", len(indexed_train_data))
    print("First five indexed interactions:", indexed_train_data[:5])


if __name__ == "__main__":
    main()
