"""
Fletcher narrative-effects analysis: which of the 25 effects
best separate top-ranked stories (rank 1-8) from bottom-ranked (49-56)?

Data: 16 Sherlock Holmes stories scored on 25 Fletcher effects (0/1/2),
      with a rank column (1-8 = top, 49-56 = bottom).

Methods applied:
  1. Sparse Logistic Regression (L1) — best for p > n binary classification
  2. Sparse Linear Classifier (LinearSVC + L1)
  3. Lasso Regression (L1-regularized linear regression on rank)
  4. Shallow Decision Tree (max_depth=2 to avoid overfitting on n=16)
  5. Leave-One-Out Cross-Validation for honest accuracy estimates
  6. Permutation test to check if results are above chance
"""

import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ── Data ─────────────────────────────────────────────────────────────
effects = [
    "1_Almighty_Heart", "2_Secret_Discloser", "3_Empathy_Generator",
    "4_Serenity_Elevator", "5_Tale_Told_From_Our_Future", "6_Vigilance_Trigger",
    "7_Fairytale_Twist", "8_Sorrow_Resolver", "9_Mind_Eye_Opener",
    "10_Butterfly_Immerser", "11_Valentine_Armor", "12_Stress_Transformer",
    "13_Virtual_Scientist", "14_Life_Evolver", "15_Gratitude_Multiplier",
    "16_Second_Look", "17_Riverbank_of_Consciousness", "18_Anarchy_Rhymer",
    "19_Humanity_Connector", "20_Revolution_Rediscovery", "21_Double_Alien",
    "22_Choose_Your_Own_Accomplice", "23_Clinical_Joy", "24_Wish_Triumphant",
    "25_Childhood_Opera"
]

stories = ["SPEC","REDH","SCAN","SILV","BLUE","MUSG","FINA","EMPT",
           "3STU","GOLD","BLAN","MISS","MAZA","STOC","VEIL","3GAB"]
ranks   = [1, 2, 3, 4, 5, 6, 7, 8, 49, 50, 51, 52, 53, 54, 55, 56]

X = np.array([
    [2,1,0,1,2,2,0,1,0,0, 0,2,2,0,0,1,0,1,0,0,0,0,2,0,0],  # SPEC
    [1,0,0,1,1,2,0,0,0,0, 0,1,2,0,0,1,1,1,0,0,0,0,1,0,0],  # REDH
    [1,1,1,1,1,1,1,0,0,0, 0,1,2,1,0,1,0,1,1,0,0,1,2,0,0],  # SCAN
    [0,1,1,1,1,1,0,1,0,0, 0,0,2,1,0,0,0,1,0,0,0,1,1,0,0],  # SILV
    [0,0,2,1,1,1,1,0,0,0, 0,0,2,1,0,0,0,1,1,0,1,0,1,0,0],  # BLUE
    [0,1,1,0,1,1,1,1,1,0,-1,1,2,1,0,0,1,1,1,1,0,1,1,0,0],  # MUSG
    [2,0,0,2,2,2,0,2,0,0, 0,2,1,0,1,1,1,1,1,0,0,1,2,0,0],  # FINA
    [1,0,1,1,2,2,1,1,1,0, 0,2,2,0,1,1,0,1,0,0,2,1,2,0,0],  # EMPT
    [0,0,2,0,1,1,1,1,0,1, 0,0,2,1,1,0,0,1,1,0,1,0,1,0,0],  # 3STU
    [1,2,1,1,1,2,0,1,0,0, 0,1,2,0,0,0,1,0,1,0,0,1,1,0,0],  # GOLD
    [1,0,0,1,1,2,2,1,1,1, 0,1,2,0,0,0,0,0,1,0,1,1,2,0,0],  # BLAN
    [0,2,1,1,1,1,0,2,0,1, 0,1,2,0,0,0,0,1,1,0,1,0,2,0,0],  # MISS
    [1,0,0,1,1,1,1,0,0,0, 0,2,2,0,0,0,0,1,1,0,0,1,2,0,0],  # MAZA
    [0,1,1,0,1,2,1,1,0,0, 0,1,2,1,1,1,0,0,0,0,0,1,1,0,0],  # STOC
    [1,2,2,1,1,2,0,1,1,1, 2,1,2,1,0,1,0,0,1,0,1,0,1,0,0],  # VEIL
    [1,1,1,1,1,1,1,1,0,0, 0,1,2,0,1,0,0,1,1,0,0,0,1,0,0],  # 3GAB
], dtype=float)

y_rank = np.array(ranks, dtype=float)
y_class = np.array([0]*8 + [1]*8)  # 0 = top, 1 = bottom

n, p = X.shape
print(f"Data: {n} stories, {p} effects")
print(f"Top stories (rank 1-8):   {stories[:8]}")
print(f"Bottom stories (rank 49-56): {stories[8:]}")
print(f"Problem: p ({p}) > n ({n}) => regularization required\n")

# ── Imports ──────────────────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression, Lasso, LassoCV
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_score, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, mean_absolute_error
import json

loo = LeaveOneOut()

# ═══════════════════════════════════════════════════════════════════════
# 1. SPARSE LOGISTIC REGRESSION (L1) — Classification: top vs bottom
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("1. SPARSE LOGISTIC REGRESSION (L1) — top vs bottom classification")
print("=" * 70)

best_acc = 0
best_C = None
for C in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l1", C=C, solver="saga",
                                   max_iter=10000, random_state=42))
    ])
    scores = cross_val_score(pipe, X, y_class, cv=loo, scoring="accuracy")
    acc = scores.mean()
    if acc > best_acc:
        best_acc = acc
        best_C = C

print(f"Best C={best_C}, LOO accuracy={best_acc:.2%}")

pipe_logreg = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(penalty="l1", C=best_C, solver="saga",
                               max_iter=10000, random_state=42))
])
pipe_logreg.fit(X, y_class)
coefs = pipe_logreg.named_steps["clf"].coef_[0]
nonzero = [(effects[i], coefs[i]) for i in range(p) if abs(coefs[i]) > 1e-6]
nonzero.sort(key=lambda x: abs(x[1]), reverse=True)

print(f"\nSelected {len(nonzero)} effects (non-zero coefficients):")
for name, c in nonzero:
    direction = "=> TOP" if c < 0 else "=> BOTTOM"
    print(f"  {name:40s}  coef={c:+.3f}  {direction}")

# ═══════════════════════════════════════════════════════════════════════
# 2. SPARSE LINEAR CLASSIFIER (LinearSVC + L1)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("2. SPARSE LINEAR CLASSIFIER (LinearSVC + L1)")
print("=" * 70)

best_acc2 = 0
best_C2 = None
for C in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(penalty="l1", C=C, dual=False, max_iter=10000,
                          random_state=42))
    ])
    scores = cross_val_score(pipe, X, y_class, cv=loo, scoring="accuracy")
    acc = scores.mean()
    if acc > best_acc2:
        best_acc2 = acc
        best_C2 = C

print(f"Best C={best_C2}, LOO accuracy={best_acc2:.2%}")

pipe_svc = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LinearSVC(penalty="l1", C=best_C2, dual=False, max_iter=10000,
                      random_state=42))
])
pipe_svc.fit(X, y_class)
coefs2 = pipe_svc.named_steps["clf"].coef_[0]
nonzero2 = [(effects[i], coefs2[i]) for i in range(p) if abs(coefs2[i]) > 1e-6]
nonzero2.sort(key=lambda x: abs(x[1]), reverse=True)

print(f"\nSelected {len(nonzero2)} effects:")
for name, c in nonzero2:
    direction = "=> TOP" if c < 0 else "=> BOTTOM"
    print(f"  {name:40s}  coef={c:+.3f}  {direction}")

# ═══════════════════════════════════════════════════════════════════════
# 3. LASSO REGRESSION (L1) — Predict rank directly
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("3. LASSO REGRESSION (L1) — predict rank (1-56)")
print("=" * 70)

pipe_lasso = Pipeline([
    ("scaler", StandardScaler()),
    ("reg", LassoCV(cv=loo, alphas=np.logspace(-3, 1, 50), random_state=42))
])
pipe_lasso.fit(X, y_rank)
lasso = pipe_lasso.named_steps["reg"]
print(f"Best alpha={lasso.alpha_:.4f}")

preds_lasso = cross_val_predict(Pipeline([
    ("scaler", StandardScaler()),
    ("reg", Lasso(alpha=lasso.alpha_, random_state=42))
]), X, y_rank, cv=loo)

mae = mean_absolute_error(y_rank, preds_lasso)
# Classification accuracy from regression predictions
pred_class_lasso = (preds_lasso > 28).astype(int)  # midpoint between 8 and 49
lasso_class_acc = accuracy_score(y_class, pred_class_lasso)

print(f"LOO MAE: {mae:.1f} rank positions")
print(f"LOO classification accuracy (threshold=28): {lasso_class_acc:.2%}")

coefs3 = lasso.coef_
nonzero3 = [(effects[i], coefs3[i]) for i in range(p) if abs(coefs3[i]) > 1e-6]
nonzero3.sort(key=lambda x: abs(x[1]), reverse=True)
print(f"\nSelected {len(nonzero3)} effects:")
for name, c in nonzero3:
    direction = "=> higher rank (top)" if c < 0 else "=> lower rank (bottom)"
    print(f"  {name:40s}  coef={c:+.3f}  {direction}")

print("\nPredicted vs actual:")
for i, (s, r, pr) in enumerate(zip(stories, ranks, preds_lasso)):
    label = "TOP" if r < 10 else "BOT"
    pred_label = "TOP" if pr < 28 else "BOT"
    match = "ok" if label == pred_label else "MISS"
    print(f"  {s:5s}  actual={r:2d} ({label})  predicted={pr:5.1f} ({pred_label})  {match}")

# ═══════════════════════════════════════════════════════════════════════
# 4. DECISION TREE (shallow, max_depth=2)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("4. DECISION TREE (max_depth=2) — classification")
print("=" * 70)

best_acc4 = 0
best_d = None
for d in [1, 2, 3]:
    tree = DecisionTreeClassifier(max_depth=d, random_state=42)
    scores = cross_val_score(tree, X, y_class, cv=loo, scoring="accuracy")
    acc = scores.mean()
    print(f"  depth={d}: LOO accuracy={acc:.2%}")
    if acc > best_acc4:
        best_acc4 = acc
        best_d = d

tree_final = DecisionTreeClassifier(max_depth=best_d, random_state=42)
tree_final.fit(X, y_class)
importances = tree_final.feature_importances_
top_feats = [(effects[i], importances[i]) for i in range(p) if importances[i] > 0]
top_feats.sort(key=lambda x: x[1], reverse=True)

print(f"\nBest depth={best_d}, LOO accuracy={best_acc4:.2%}")
print("Tree splits on:")
for name, imp in top_feats:
    print(f"  {name:40s}  importance={imp:.3f}")

# Print tree rules
from sklearn.tree import export_text
print("\nTree rules:")
print(export_text(tree_final, feature_names=effects, max_depth=best_d))

# ═══════════════════════════════════════════════════════════════════════
# 5. PERMUTATION TEST — is the result above chance?
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("5. PERMUTATION TEST — is the best accuracy above chance?")
print("=" * 70)

np.random.seed(42)
n_perms = 1000
perm_accs = []
for _ in range(n_perms):
    y_perm = np.random.permutation(y_class)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l1", C=best_C, solver="saga",
                                   max_iter=10000, random_state=42))
    ])
    scores = cross_val_score(pipe, X, y_perm, cv=loo, scoring="accuracy")
    perm_accs.append(scores.mean())

perm_accs = np.array(perm_accs)
p_value = (perm_accs >= best_acc).mean()
print(f"Observed LOO accuracy: {best_acc:.2%}")
print(f"Mean permutation accuracy: {perm_accs.mean():.2%} +/- {perm_accs.std():.2%}")
print(f"p-value: {p_value:.4f}")
if p_value < 0.05:
    print("=> SIGNIFICANT at p < 0.05: the effects DO distinguish top from bottom")
else:
    print("=> NOT significant: cannot conclude the effects distinguish top from bottom")

# ═══════════════════════════════════════════════════════════════════════
# 6. SUMMARY — which effects matter most?
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("6. CONSENSUS: effects that appear across multiple methods")
print("=" * 70)

all_selected = {}
for name, c in nonzero:
    all_selected.setdefault(name, []).append(("SparseLogReg", c))
for name, c in nonzero2:
    all_selected.setdefault(name, []).append(("SparseLinSVC", c))
for name, c in nonzero3:
    all_selected.setdefault(name, []).append(("Lasso", c))
for name, imp in top_feats:
    all_selected.setdefault(name, []).append(("DecTree", imp))

consensus = [(name, len(methods), methods)
             for name, methods in all_selected.items()]
consensus.sort(key=lambda x: x[1], reverse=True)

print(f"\n{'Effect':<42s} {'#Methods':>8s}  Found by")
print("-" * 80)
for name, count, methods in consensus:
    method_names = ", ".join(m[0] for m in methods)
    print(f"{name:<42s} {count:>5d}     {method_names}")

# ═══════════════════════════════════════════════════════════════════════
# 7. MEAN EFFECT SCORES — top vs bottom
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("7. MEAN SCORES: top-8 vs bottom-8 stories")
print("=" * 70)

X_top = X[:8]
X_bot = X[8:]
print(f"\n{'Effect':<42s} {'Top mean':>8s} {'Bot mean':>8s} {'Diff':>8s}")
print("-" * 70)
for i, eff in enumerate(effects):
    m_top = X_top[:, i].mean()
    m_bot = X_bot[:, i].mean()
    diff = m_top - m_bot
    marker = " ***" if abs(diff) > 0.5 else ""
    print(f"{eff:<42s} {m_top:>8.2f} {m_bot:>8.2f} {diff:>+8.2f}{marker}")
