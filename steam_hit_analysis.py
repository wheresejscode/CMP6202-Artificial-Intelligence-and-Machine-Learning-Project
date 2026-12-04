#CMP 6202 Individual Project
#Run with python steam_hit_analysis.py
# Needs steam_game_hits.csv file in the same directory

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

# Added by claude
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("figures", exist_ok=True)

from sklearn.model_selection import ( train_test_split, StratifiedKFold, GridSearchCV, cross_validate, cross_val_predict)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import ( StandardScaler, OneHotEncoder, FunctionTransformer )
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ( accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, average_precision_score, precision_recall_curve, roc_curve)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
SEED = 42
os.makedirs("figures", exist_ok=True)

# 1. Load the data and check it

df = pd.read_csv("steam_game_hits.csv")
print("Shape: ", df.shape)
print("Missing values: ", df.isna().sum().sum())
print("Duplicate rows: ", df.duplicated().sum())
print("game_id unique: ", df["game_id"].is_unique)
print("Distinct titles: ", df['title'].nunique())
print("Hit Rate:", round(df['hit'].mean(), 3))

# check that hit really is top 20% of revenue
cutoff = df.loc[df['hit'] == 1, 'revenue_musd'].min()
print("Revenue cutoff for hit games (USD m): ", round(cutoff, 2))
print("Rule reproduces label:", ((df["revenue_musd"] >= cutoff) == df["hit"]).all())

outcomes = ["num_reviews", "owners_k", "peak_concurrent_players", "revenue_musd", "hit"]
features = [c for c in df.columns if c not in outcomes + ["game_id", "title"]]
cat_cols = ["genre"]
num_cols = [c for c in features if c not in cat_cols]
print("Num of Features: ", len(features))

# 2. Split data before exploring
train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df['hit'])
X_train, y_train = train[features], train['hit']
X_test, y_test = test[features], test['hit']
print("\nTrain:", len(train), "rows, hit rate", round(y_train.mean(), 3))
print ("Test :", len(test), "rows, hit rate", round(y_test.mean(), 3))

#3 Exploratory data analysis (Training data only)
print("\n--- EDA ---")
print("Revenue mean / median:", round(train["revenue_musd"].mean(), 2), "/", round(train["revenue_musd"].median(), 2))
print("Revenue skew raw / log:", round(train["revenue_musd"].skew(), 2), "/", round(np.log(train["revenue_musd"]).skew(), 2))

#skew and outliers (IQR rule)
for col in ["wishlists_k", "trailer_views_k", "file_size_gb"]:
    q1, q3 = train[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = ((train[col] < (q1 - 1.5 * iqr)) | (train[col] > (q3 + 1.5 * iqr))).mean() * 100
    print(col, "skew", round(train[col].skew(), 1), "-> after log", round(np.log1p(train[col]).skew(), 2), "| outliers", round(outliers, 1), "%")

#hit rate by genre + chi square test
genre_rate = train.groupby("genre")["hit"].mean().sort_values(ascending=False)
print("\nHit rate by genre:\n" , (genre_rate * 100).round(1))
chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(train["genre"], train["hit"]))
print("Genre chi square:", round(chi2, 1), "df", dof, "p", p)

# indie, multiplayer and price
print("\nHit rate by indie:\n", (train.groupby("is_indie")["hit"].mean() * 100).round(1))
print("Indie chi square p:", stats.chi2_contingency(pd.crosstab(train["is_indie"], train["hit"]))[1])
print("Hit rate by multiplayer:\n", (train.groupby("has_multiplayer")["hit"].mean() * 100).round(1).to_dict())

bands = pd.cut(train["price_usd"], [-0.01, 0, 9.99, 19.99, 39.99, 100], labels=["Free", "under 10", "10 to 19.99", "20 to 39.99", "40 plus"])
print("Hit rate by price band:\n", (train.groupby(bands, observed=True)["hit"].mean() * 100).round(1))
print("Hit rate by year:\n", (train.groupby("release_year")["hit"].mean() * 100).round(1).to_dict())

# wishlists and review scores (Mann whitney and spearman correlation)
for col in ["wishlists_k", "metacritic_score", "steam_positive_pct", "trailer_views_k"]:
    hits = train.loc[train["hit"] == 1, col]
    others = train.loc[train["hit"] == 0, col]
    p = stats.mannwhitneyu(hits, others).pvalue
    rho = stats.spearmanr(train[col], train["hit"])[0]
    print(col, "| median hit", round(hits.median(), 1), "| median other", round(others.median(), 1), "| MW p", p, "| spearman with hit", round(rho, 2))

print("\nOverlapping features (Spearman):")
print(" team size vs is_indie:", round(stats.spearmanr(train["team_size"], train["is_indie"])[0], 2))
print(" metacritic_score vs steam_positive_pct:", round(stats.spearmanr(train["metacritic_score"], train["steam_positive_pct"])[0], 2))
print(" wishlists vs trailer views:", round(stats.spearmanr(train["wishlists_k"], train["trailer_views_k"])[0], 2))

# deciles
wish_decile = pd.qcut(train["wishlists_k"], 10, labels=False)
meta_decile = pd.qcut(train["metacritic_score"], 10, labels=False , duplicates="drop")
wish_rate = train.groupby(wish_decile)["hit"].mean() * 100
meta_rate = train.groupby(meta_decile)["hit"].mean() * 100

#4. Preprocessing and modeling

#skewed columns get log(1 + x) then scailing, for logistic regression only
log_cols = ["wishlists_k", "trailer_views_k", "file_size_gb", "team_size", "dlc_count", "languages_supported"]

def linar_preprocessor(numeric, logged):
    #logged: the skewed columns, the rest of the numeric ones are just scaled
    others = [c for c in numeric if c not in logged]
    log_part = Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("log", log_part, [c for c in numeric if c in logged]),
        ("num", StandardScaler(), others),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])


def tree_preprocessor(numeric):
    #trees do not care about scale, so numbers pass straight through
    return ColumnTransformer([
        ("num", "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])

def make_model(name, numeric, logged=log_cols):
    """Return (Pipeline, grid of settings to try)."""
    if name == "Logistic regression":
        model = Pipeline([("preprocess", linar_preprocessor(numeric, logged)), ("model", LogisticRegression(class_weight="balanced", max_iter=2000))])
        grid = {"model__C": [0.01, 0.1, 1, 10]}
    elif name == "Decision tree":
        model = Pipeline([("preprocess", tree_preprocessor(numeric)), ("model", DecisionTreeClassifier(class_weight="balanced", random_state=SEED))])
        grid = {"model__max_depth": [3, 5, 8], "model__min_samples_leaf": [20,50]}
    elif name == "Random forest":
        model = Pipeline([("preprocess", tree_preprocessor(numeric)), ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=2))])
        grid = {"model__max_depth": [6, 12, None], "model__min_samples_leaf": [5,20]}
    else: # gradient boosting
        model = Pipeline([("preprocess", tree_preprocessor(numeric)), ("model", HistGradientBoostingClassifier(early_stopping=True, random_state=SEED))])
        grid = {"model__learning_rate": [0.03, 0.1], "model__max_depth": [3, 5], "model__max_leaf_nodes": [15, 31], "model__l2_regularization": [0.0, 1.0]}
    return model, grid

def get_scores(y_true, probs, threshold=0.5):
    guess = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, guess),
        "precision": precision_score(y_true, guess, zero_division=0),
        "recall": recall_score(y_true, guess),
        "f1": f1_score(y_true, guess),
        "roc_auc": roc_auc_score(y_true, probs),
        "pr_auc": average_precision_score(y_true, probs)
    }

def tune(name, Xtr, numeric, logged=log_cols):
    """Grid search with 5 fold cross validation, returns best model and scores on training data."""
    model, grid = make_model(name, numeric, logged)
    search = GridSearchCV(model, grid, cv=cv, scoring="average_precision", n_jobs=2)
    search.fit(Xtr, y_train)
    return search.best_estimator_, search.best_params_

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

# 5. Train and compare models
print("\n--- All Models ---")
model_names = ["Logistic regression", "Decision tree", "Random forest", "Gradient boosting"]

#dummy baseline
dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
dummy_scores = get_scores(y_test, dummy.predict_proba(X_test)[:, 1])

best_models, test_probs = {}, {}
train_scores, cv_scores, test_scores, default_scores = {}, {}, {}, {}
scoring = {"f1": "f1", "pr_auc": "average_precision"}

for name in model_names:
    #
    plain_model, _ = make_model(name, num_cols)
    plain_model.fit(X_train, y_train)
    default_scores[name] = get_scores(y_test, plain_model.predict_proba(X_test)[:, 1])

    #
    best, params = tune(name, X_train, num_cols)
    best_models[name] = best
    test_probs[name] = best.predict_proba(X_test)[:, 1]
    test_scores[name] = get_scores(y_test, test_probs[name])
    train_scores[name] = get_scores(y_train, best.predict_proba(X_train)[:, 1])
    res = cross_validate(best, X_train, y_train, cv=cv, scoring=scoring)
    cv_scores[name] = {"f1": res["test_f1"].mean(), "pr_auc": res["test_pr_auc"].mean(), "pr_auc_sd": res["test_pr_auc"].std()}
    print(name, "best settings", params)

print("\nTable 2: seen, cross validated and unseen (F1 and PR AUC)")
t2 = pd.DataFrame({
    "Train F1": {n: train_scores[n]["f1"] for n in model_names},
    "CV F1": {n: cv_scores[n]["f1"] for n in model_names},
    "Test F1": {n: test_scores[n]["f1"] for n in model_names},
    "Train PR AUC": {n: train_scores[n]["pr_auc"] for n in model_names},
    "CV PR AUC": {n: cv_scores[n]["pr_auc"] for n in model_names},
    "Test PR AUC": {n: test_scores[n]["pr_auc"] for n in model_names}})
print(t2.round(3))
print("CV PR AUC standard deviations:", {n: round(cv_scores[n]["pr_auc_sd"],3) for n in model_names})

print("\nTable 3: test set results (threshold 0.5)")
t3 = pd.DataFrame({"Dummy baseline": dummy_scores, **test_scores}).T
print(t3.round(3))

print("\nUntuned test scores (to see the effect of tuning):")
print(pd.DataFrame(default_scores).T.round(3))

# 6. feature engineering test
def add_features(d):
    d = d.copy()
    d["wishlist_per_trailer_view"] = d["wishlists_k"] / (d["trailer_views_k"] + 1)
    d["wishlists_per_dev"] = d["wishlists_k"] / d["team_size"]
    d["is_free"] = (d["price_usd"] == 0).astype(int)
    d["game_age"] = 2025 - d["release_year"]
    d["score_gap"] = d["metacritic_score"] - d["steam_positive_pct"]
    d["log_wishlists_x_meta"] = np.log1p(d["wishlists_k"]) * d["metacritic_score"] / 100
    return d

new_cols = ["wishlist_per_trailer_view", "wishlists_per_dev", "is_free", "game_age","score_gap", "log_wishlists_x_meta"]
X_train_eng, X_test_eng = add_features(X_train), add_features(X_test)
log_cols_eng = log_cols + ["wishlist_per_trailer_view", "wishlists_per_dev"]

print("\n--- Feature engineering (test set) ---")
for name in ["Logistic regression", "Random forest", "Gradient boosting"]:
    best, _ = tune(name, X_train_eng, num_cols + new_cols, log_cols_eng)
    s = get_scores(y_test, best.predict_proba(X_test_eng)[:,1])
    print(name, "PR AUC", round(s["pr_auc"], 3), "F1", round(s["f1"], 3))

#7. Are review scores important?
print("\n--- Sensitivity: dropping features that may not exist at launch ---")
tests = {
    "all 15 features": [],
    "drop steam_positive_pct": ["steam_positive_pct"],
    "drop both review scores": ["steam_positive_pct", "metacritic_score"]
}
for label, dropped in tests.items():
    keep_num = [c for c in num_cols if c not in dropped]
    for name in ["Logistic regression", "Gradient boosting"]:
        best, _ = tune(name, X_train[keep_num + cat_cols], keep_num)
        s = get_scores(y_test, best.predict_proba(X_test[keep_num + cat_cols])[:,1])
        print(label, "|", name, "| PR AUC", round(s["pr_auc"], 3), "| F1",round(s["f1"],3), "| ROC AUC", round(s["roc_auc"], 3))

#8. Picking the final model and its threshold (training data only)

print("\n--- Final Model ---")
final_name = max(model_names, key=lambda n: cv_scores[n]["pr_auc"])
final = best_models[final_name]
print("final model (highest CV PR AUC):", final_name)
#threshold from out of fold training predictions, never from the test set
oof = cross_val_predict(final, X_train, y_train, cv=cv, method="predict_proba")[:,1]
prec, rec, thr = precision_recall_curve(y_train, oof)
f1_values = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
threshold = thr[np.argmax(f1_values)]
print("chosen threshold:", round(threshold, 3))

final_probs = test_probs[final_name]
final_scores = get_scores(y_test, final_probs, threshold)
print("Test scores at that threshold:", {k: round(v,3) for k, v in final_scores.items()})
cm_test = confusion_matrix(y_test, (final_probs >= threshold).astype(int))
cm_train = confusion_matrix(y_train, (final.predict_proba(X_train)[:,1] >= threshold).astype(int))
print("test confusion matrix [[TN, FP], [FN, TP]]:\n", cm_test)
#bootstrap 95% intervals on the test set (the model still fixed)
rng = np.random.default_rng(SEED)
y_arr = y_test.values
boot = {"f1": [], "pr_auc": [], "roc_auc": []}
for i in range(1000):
    idx = rng.choice(len(y_arr), len(y_arr))
    boot["f1"].append(f1_score(y_arr[idx], final_probs[idx] >= threshold))
    boot["pr_auc"].append(average_precision_score(y_arr[idx], final_probs[idx]))
    boot["roc_auc"].append(roc_auc_score(y_arr[idx], final_probs[idx]))
for k, v in boot.items():
    print("Bootstrap 95% interval for", k, ":", round(np.percentile(v,2.5), 3), "to", round(np.percentile(v, 97.5), 3))

#permutation importance on the test set

imp = permutation_importance(final, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=2)
importance = pd.Series (imp.importances_mean, index=features).sort_values(ascending=False)
print("\nPermutation importance (drop in PR AUC):\n", importance.head(8).round(3))

#9. Figures

#figure 1
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].hist(train["revenue_musd"], bins=60, color="steelblue")
ax[0].set_title("Revenue (raw)")
ax[0].set_xlabel("Revenue (USD millions)")
ax[0].set_ylabel("Number of games")
ax[1].hist(np.log10(train["revenue_musd"]), bins=60, color="steelblue")
ax[1].axvline(np.log10(cutoff), color="orange", linestyle="--", label="Hit cut off (top 20%)")
ax[1].set_title("Revenue (log10 scale)")
ax[1].set_xlabel("log10 revenue (USD millions)")
ax[1].legend()
plt.tight_layout()
plt.savefig("figures/figure1_revenue_distribution.png", dpi=150)
plt.close() #Claude helped debug the code as i had problems producing the figures

#Figure 2
plt.figure(figsize=(7, 4))
plt.barh(genre_rate.index[::-1], genre_rate.values[::-1] * 100, color="steelblue")
plt.axvline(train["hit"].mean() * 100, color="orange", linestyle="--", label="Overall 20%")
plt.xlabel("Hit rate (%)")
plt.title("Hit rate by genre (training data)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/figure2_hit_rate_by_genre.png", dpi=150)
plt.close()

#Figure 3
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].plot(range(1, 11), wish_rate.values, marker="o", color="steelblue")
ax[0].set_xlabel("Wishlist decile (1 = lowest)")
ax[0].set_ylabel("Hit rate (%)")
ax[0].set_title("Hit rate by pre launch wishlists")
ax[1].plot(range(1, len(meta_rate) + 1), meta_rate.values, marker="o", color="orange")
ax[1].set_xlabel("Metacritic decile (1 = lowest)")
ax[1].set_ylabel("Hit rate (%)")
ax[1].set_title("Hit rate by critic score")
plt.tight_layout()
plt.savefig("figures/figure3_wishlists_and_metacritic.png", dpi=150)
plt.close()

#Figure 4
corr = train[num_cols + ["hit"]].corr(method="spearman")
plt.figure(figsize=(7.5, 6))
plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(label="Spearman correlation")
plt.xticks(range(len(corr)), corr.columns, rotation=75, ha="right")
plt.yticks(range(len(corr)), corr.columns)
plt.title("Spearman correlations (training data)")
plt.tight_layout()
plt.savefig("figures/figure4_correlation_heatmap.png", dpi=150)
plt.close()

#Figure 5
fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
for a, cm, title in [(ax[0], cm_train, "Training data (Seen)"), (ax[1], cm_test, "Test data (unseen)")]:
    a.imshow(cm, cmap="Blues")
    a.set_title(title)
    a.set_xticks([0, 1])
    a.set_xticklabels(["Not hit", "Hit"])
    a.set_yticks([0, 1])
    a.set_yticklabels(["Not hit", "Hit"])
    a.set_xlabel("Predicted")
    a.set_ylabel("Actual")
    a.grid(False)
    for i in range(2):
        for j in range(2):
            a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.suptitle(final_name + ", threshold " + str(round(threshold, 2)))
plt.tight_layout()
plt.savefig("figures/figure5_confusion_matrices.png", dpi=150)
plt.close()

# Figure 6:
metrics_to_plot = ["accuracy", "precision", "recall", "f1", "pr_auc"]
width = 0.16
plt.figure(figsize=(8, 4))
for i, m in enumerate(metrics_to_plot):
    plt.bar(np.arange(4) + i * width, [test_scores[n][m] for n in model_names], width ,label=m)
plt.xticks(np.arange(4) + 2 * width, model_names)
plt.ylim(0, 1)
plt.ylabel("Score (test set)")
plt.title("Model comparison on the test set")
plt.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
plt.tight_layout()
plt.savefig("figures/figure6_model_comparison.png", dpi=150)
plt.close()

#Figure 7
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for name in model_names:
    fpr, tpr, _ = roc_curve(y_test, test_probs[name])
    ax[0].plot(fpr, tpr, label=name)
    p_, r_, _ = precision_recall_curve(y_test, test_probs[name])
    ax[1].plot(r_, p_, label = name)
ax[0].plot([0, 1], [0, 1], "k:")
ax[0].set_xlabel("False positive rate")
ax[0].set_ylabel("True positive rate")
ax[0].set_title("ROC curves (test set)")
ax[1].axhline(y_test.mean(), color="k", linestyle=":")
ax[1].set_xlabel("Recall")
ax[1].set_ylabel("Precision")
ax[1].set_title("Precision recall curves (test set)")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig("figures/figure7_roc_and_pr_curves.png", dpi=150)
plt.close()

#Figure 8
top = importance.head(10)[::-1]
plt.figure(figsize=(6.5, 4))
plt.barh(top.index, top.values, color="lightblue")
plt.xlabel("Drop in PR AUC when the feature is shuffled")
plt.title("Permutation importance (" + final_name +", test set)")
plt.tight_layout()
plt.savefig("figures/figure8_permutation_importance.png", dpi=150)
plt.close()

print("\nDone. Figures are in the figures folder")
