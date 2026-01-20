from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score

def evaluate(model, X, y):
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = model.predict(X)

    return {
        "roc_auc": round(roc_auc_score(y, y_prob), 4),
        "recall": round(recall_score(y, y_pred), 4),
        "precision": round(precision_score(y, y_pred), 4),
        "f1_score": round(f1_score(y, y_pred), 4)
    }
