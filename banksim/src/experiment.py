import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import KDTree
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, pairwise_distances, silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bs140513_032310.csv.zip"
RESULTS = ROOT / "data" / "experiment.zip"

FEATURES = ["amount", "avg_spending", "amount_ratio", "history_count",
            "amount_zscore", "is_new_merchant"]
SEED = 42

SPLITS = [(0, 107, 50000), (108, 143, 5000), (144, 179, 10000)]


def behavioral_features(raw):
    df = raw.copy()

    df["squared"] = df["amount"] ** 2
    daily = df.groupby(["customer", "step"], sort=True).agg(
        count=("amount", "size"), total=("amount", "sum"), squares=("squared", "sum"))

    past = daily.groupby(level="customer").cumsum() - daily
    count = past["count"]
    mean = past["total"].div(count.replace(0, np.nan))

    variance = past["squares"].div(count.replace(0, np.nan)) - mean ** 2
    daily["history_count"] = count
    daily["avg_spending"] = mean.fillna(0)
    daily["prior_sd"] = np.sqrt(variance.clip(lower=0)).where(count > 1, 0).fillna(0)
    df = df.join(daily[["history_count", "avg_spending", "prior_sd"]], on=["customer", "step"])

    df["avg_spending"] = df["avg_spending"].where(df["history_count"] > 0, df["amount"])
    df["amount_ratio"] = df["amount"].div(df["avg_spending"].replace(0, np.nan)).fillna(1)

    difference = df["amount"] - df["avg_spending"]
    df["amount_zscore"] = difference.div(df["prior_sd"].clip(lower=1)).where(df["history_count"] >= 2, 0)

    first = df.groupby(["customer", "merchant"])["step"].transform("min")
    df["is_new_merchant"] = (df["step"] == first).astype(int)
    return df.drop(columns=["squared"])


def count_fraud_votes(neighbor_indexes, y_train):
    votes = []
    for neighbors in neighbor_indexes:
        count = 0
        for index in neighbors:
            if y_train[index] == 1:
                count += 1
        votes.append(count)
    return np.array(votes)


def evaluate_knn(X_train, y_train, X_val, y_val, X_test):
    tree = KDTree(X_train, leaf_size=30, metric="euclidean")
    candidates = []
    best_k = 3
    best_f1 = -1
    for k in [3, 5, 7, 9, 11]:
        val_distances, val_indexes = tree.query(X_val, k=k)
        votes = count_fraud_votes(val_indexes, y_train)
        prediction = []
        for vote in votes:
            if vote > k / 2:
                prediction.append(1)
            else:
                prediction.append(0)
        cm = confusion_matrix(y_val, prediction, labels=[1, 0])
        TP, FN, FP, TN = cm.ravel()
        f1 = float(2 * TP / (2 * TP + FP + FN)) if 2 * TP + FP + FN else 0.0
        candidates.append({"k": k, "f1": f1})
        if f1 > best_f1:
            best_k = k
            best_f1 = f1
            val_votes = votes
    distances, indexes = tree.query(X_test, k=best_k)
    votes = count_fraud_votes(indexes, y_train)
    return {"k": best_k, "candidates": candidates}, votes, distances.mean(axis=1), val_votes


def euclidean_distances(points, centers):
    difference = points - centers
    squared = difference ** 2
    distance = np.sqrt(np.sum(squared, axis=1))
    return distance


def nearest_centroids(points, centers):
    distances = []
    for center in centers:
        distances.append(euclidean_distances(points, center))
    distances = np.array(distances).T
    labels = []
    for row in distances:
        values = row.tolist()
        labels.append(values.index(min(values)))
    return np.array(labels)


def evaluate_clusters(train_x, val_x, test_x, diagnostic_size=2000):
    rng = np.random.default_rng(SEED)
    indexes = rng.choice(len(val_x), min(diagnostic_size, len(val_x)), replace=False)
    diagnostic = val_x[indexes]
    distances = pairwise_distances(diagnostic)
    np.fill_diagonal(distances, 0)
    candidates = []
    best_score = -float("inf")
    best_k = 2
    best_centers = None
    best_labels = None
    for k in range(2, 11):
        model = KMeans(n_clusters=k, init="k-means++", random_state=SEED, n_init=10)
        model.fit(train_x)
        centers = model.cluster_centers_
        train_ids = model.labels_
        prediction = nearest_centroids(diagnostic, centers)
        inertia = model.inertia_
        valid = 1 < len(np.unique(prediction)) < len(diagnostic)
        score = float(silhouette_score(distances, prediction, metric="precomputed")) if valid else -1.0
        db = float(davies_bouldin_score(diagnostic, prediction)) if valid else None
        candidates.append({"k": k, "silhouette": score, "inertia": float(inertia), "davies_bouldin": db})
        if score > best_score:
            best_k = k
            best_centers = centers
            best_labels = train_ids
            best_score = score

    train_dist = euclidean_distances(train_x, best_centers[best_labels])
    mean_dist = []
    for i in range(best_k):
        cluster_distances = train_dist[best_labels == i]
        mean_dist.append(cluster_distances.mean())
    mean_dist = np.array(mean_dist)
    if np.any(mean_dist <= 0):
        raise ValueError("A training cluster has zero distance scale.")

    val_ids = nearest_centroids(val_x, best_centers)
    val_distances = euclidean_distances(val_x, best_centers[val_ids])
    val_scores = val_distances / mean_dist[val_ids]
    ids = nearest_centroids(test_x, best_centers)
    test_distances = euclidean_distances(test_x, best_centers[ids])
    scores = test_distances / mean_dist[ids]

    threshold = float(np.quantile(val_scores, 0.99))

    projection = PCA(n_components=2, svd_solver="full")
    projection.fit(train_x)
    info = {"k": best_k, "candidates": candidates, "threshold": threshold,
            "centers": projection.transform(best_centers).tolist(),
            "variance": projection.explained_variance_ratio_.tolist(),
            "training_cluster_mean_distances": mean_dist.tolist()}
    return info, ids, scores, projection.transform(test_x), val_scores


def forward_validation(development):
    blocks = np.array_split(np.arange(144), 11)
    predictions = []
    folds = []
    for i in range(1, len(blocks)):
        days = np.concatenate(blocks[:i])
        boundary = int(len(days) * 0.8)
        fit = development[development.step.isin(days[:boundary])]
        validation = development[development.step.isin(days[boundary:])]
        test = development[development.step.isin(blocks[i])]
        scaler = StandardScaler()
        train_x = scaler.fit_transform(fit[FEATURES])
        val_x = scaler.transform(validation[FEATURES])
        test_x = scaler.transform(test[FEATURES])
        with threadpool_limits(limits=1):
            knn, votes, distances, val_votes = evaluate_knn(train_x, fit.fraud.to_numpy(), val_x,
                                                              validation.fraud.to_numpy(), test_x)
            km, ids, scores, projection, val_scores = evaluate_clusters(train_x, val_x, test_x, 1000)
        out = test.copy()
        out.insert(0, "row_id", out.index)
        out["fold"] = i
        out["fraud_votes"] = votes
        out["neighbor_distance"] = distances
        out["knn_score"] = votes / knn["k"]
        out["knn_flag"] = (votes > knn["k"] / 2).astype(int)
        out["cluster"] = ids
        out["anomaly_score"] = scores
        out["cluster_flag"] = (scores >= km["threshold"]).astype(int)
        predictions.append(out)
        folds.append({"fold": i, "fit_start": int(days[0]), "fit_end": int(days[boundary-1]),
                      "val_start": int(days[boundary]), "val_end": int(days[-1]),
                      "test_start": int(blocks[i][0]), "test_end": int(blocks[i][-1]),
                      "fit_size": len(fit), "val_size": len(validation), "test_size": len(test),
                      "knn": knn, "clusters": km})
        print(f"Forward fold {i}/10 | {len(test):,} rows | KNN {knn['k']} | K-means {km['k']}", flush=True)
    return pd.concat(predictions, ignore_index=True), folds


def run():

    raw = pd.read_csv(DATA)
    rows, columns = raw.shape
    missing = raw.isnull().sum().sum()
    duplicates = raw.duplicated().sum()
    quality = {"rows": rows, "columns": columns,
               "missing": int(missing), "duplicates": int(duplicates)}
    if quality["missing"] or quality["duplicates"]:
        raise ValueError("Dataset differs from the supplied clean BankSim file. Check missing or duplicate rows.")
    for col in ["customer", "merchant", "category"]:
        raw[col] = raw[col].str.strip("'")
    quality.update({"customers": raw["customer"].nunique(),
                    "merchants": raw["merchant"].nunique(),
                    "categories": raw["category"].nunique(),
                    "fraud": int(raw["fraud"].sum())})

    daily = raw.groupby("step").agg(transactions=("fraud", "size"), fraud=("fraud", "sum"),
                                    mean_amount=("amount", "mean")).reset_index()
    print("Engineering features from earlier days across the full CSV...", flush=True)
    frame = behavioral_features(raw[["step", "customer", "merchant", "category", "amount", "fraud"]])

    samples = []
    for start, end, size in SPLITS:
        window = frame[(frame["step"] >= start) & (frame["step"] <= end)]
        # Preserve seeded sample order: centroid initialization depends on input order.
        sample = window.sample(n=size, random_state=SEED)
        samples.append(sample)
    train, validation, test = samples

    scaler = StandardScaler()
    scaler.fit(train[FEATURES])
    train_x = scaler.transform(train[FEATURES])
    val_x = scaler.transform(validation[FEATURES])
    test_x = scaler.transform(test[FEATURES])
    print("Selecting KNN by validation F1; selecting K-means by validation silhouette...", flush=True)

    with threadpool_limits(limits=1):
        knn, votes, neighbor_dist, val_votes = evaluate_knn(train_x, train.fraud.to_numpy(), val_x,
                                                 validation.fraud.to_numpy(), test_x)
        km, ids, scores, projection, val_scores = evaluate_clusters(train_x, val_x, test_x)

    out = test.copy()
    out.insert(0, "row_id", out.index)
    out["fraud_votes"] = votes
    out["neighbor_distance"] = neighbor_dist

    out["knn_score"] = votes / knn["k"]
    predictions = []
    for vote in votes:
        if vote > knn["k"] / 2:
            predictions.append(1)
        else:
            predictions.append(0)
    out["knn_flag"] = predictions
    out["cluster"] = ids
    out["anomaly_score"] = scores

    flags = []
    for score in scores:
        if score >= km["threshold"]:
            flags.append(1)
        else:
            flags.append(0)
    out["cluster_flag"] = flags
    out["pc1"] = projection[:, 0]
    out["pc2"] = projection[:, 1]
    print("Preparing standalone model evidence...", flush=True)
    val = validation.copy()
    val["fraud_votes"] = val_votes
    val["knn_score"] = val_votes / knn["k"]
    val["knn_flag"] = (val_votes > knn["k"] / 2).astype(int)
    val["anomaly_score"] = val_scores
    val["cluster_flag"] = (val_scores >= km["threshold"]).astype(int)

    split_info = []
    for i in range(len(SPLITS)):
        start, end, size = SPLITS[i]
        part = samples[i]
        split_info.append({"start": start, "end": end, "size": size,
                           "fraud": int(part["fraud"].sum())})
    info = {"quality": quality, "seed": SEED, "knn": knn, "clusters": km,
            "splits": split_info}
    oof, folds = forward_validation(pd.concat([train, validation]))
    info["folds"] = folds
    info["warmup_size"] = len(train) + len(validation) - len(oof)
    assert oof.row_id.is_unique and not set(oof.row_id).intersection(out.row_id)

    with tempfile.TemporaryDirectory(dir=RESULTS.parent) as work:
        tmp = Path(work) / "experiment.zip"
        with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
            archive.writestr("run.json", json.dumps(info, indent=2, allow_nan=False))
            archive.writestr("test.csv", out.to_csv(index=False))
            archive.writestr("daily.csv", daily.to_csv(index=False))
            archive.writestr("validation.csv", val.to_csv(index=False))
            archive.writestr("oof.csv", oof.to_csv(index=False))
        os.replace(tmp, RESULTS)
    print(f"Saved {RESULTS.name} | KNN k={knn['k']} | {km['k']} clusters | threshold {km['threshold']:.4f}")


if __name__ == "__main__":
    run()
