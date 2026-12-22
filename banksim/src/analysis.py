import json
from zipfile import ZipFile

import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from .experiment import RESULTS


MODELS = {
    "KNN": ("knn_score", "knn_flag"),
    "K-means": ("anomaly_score", "cluster_flag"),
}
PERIODS = ("Regular holdout", "10-fold pooled OOF")
METRICS = ("accuracy", "precision", "recall", "f1", "ap", "roc_auc")


def confusion_metrics(actual, predicted):
    cm = confusion_matrix(actual, predicted, labels=[1, 0])
    TP, FN, FP, TN = map(int, cm.ravel())
    total = TP + FN + FP + TN
    accuracy = precision = recall = f1 = 0.0
    if total > 0:
        accuracy = (TP + TN) / total
    if TP + FP > 0:
        precision = TP / (TP + FP)
    if TP + FN > 0:
        recall = TP / (TP + FN)
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return {"tp": TP, "fp": FP, "tn": TN, "fn": FN, "accuracy": accuracy,
            "precision": precision, "recall": recall, "f1": f1}


class Study:

    def __init__(self, path=RESULTS):
        with ZipFile(path) as archive:
            self.info = json.load(archive.open("run.json"))
            self.test = pd.read_csv(archive.open("test.csv"))
            self.daily = pd.read_csv(archive.open("daily.csv"))
            self.oof = pd.read_csv(archive.open("oof.csv"))
            self.cluster_map = self.test[["row_id", "cluster", "pc1", "pc2"]].copy()
        self.metrics = {}
        self.oof_metrics = {}
        self.fold_metrics = {}
        self.fold_summary = {}
        for name in MODELS:
            self.metrics[name] = self.evaluate(name)
            self.oof_metrics[name] = self.evaluate(name, self.oof)
            self.fold_metrics[name] = []
            for fold, frame in self.oof.groupby("fold"):
                self.fold_metrics[name].append({"fold": int(fold), **self.evaluate(name, frame)})
            table = pd.DataFrame(self.fold_metrics[name])
            self.fold_summary[name] = {key: (float(table[key].mean()), float(table[key].std(ddof=1))) for key in METRICS}


    def evaluate(self, name, frame=None):
        if frame is None:
            frame = self.test
        score, flag = MODELS[name]
        actual = frame["fraud"].to_numpy()
        predicted = frame[flag].to_numpy()
        result = confusion_metrics(actual, predicted)
        result["ap"] = float(average_precision_score(actual, frame[score]))
        result["roc_auc"] = float(roc_auc_score(actual, frame[score]))
        result["n"] = len(frame)
        return result


    def threshold(self, name):
        if name == "KNN":
            return 0.5
        if name == "K-means":
            return self.info["clusters"]["threshold"]
        raise ValueError(f"Unknown model: {name}")


