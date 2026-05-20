import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import label_binarize
from matplotlib import font_manager

# =========================
# FONT
# =========================
font_path = "font/IBMPlexMono-Regular.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()

# =========================
# GLOBAL STYLE
# =========================
plt.rcParams.update({
    "figure.figsize": (6, 4),
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "legend.fontsize": 10,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10
})

# =========================
# LINE PLOTS
# =========================
def plot_loss(history, save_dir,acc=False):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure()
    plt.plot(history["loss"], label="Train Loss", linestyle='-', color="#e28615")
    plt.plot(history["val_loss"], label="Test Loss", linestyle='-')
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    if acc:
        plt.plot(history["accuracy"], label="Train Accuracy", linestyle='--', color="#ec563c")
        plt.plot(history["val_accuracy"], label="Test Accuracy", linestyle='--', color="#225c15")
        plt.ylabel("Value")
        plt.title("Loss & Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "history.png"))
    plt.close()
    
# =========================
# CONFUSION MATRIX
# =========================
def plot_confusion_matrix(train_true, train_pred,
                          test_true, test_pred,
                          classes, save_path):

    cm_train = confusion_matrix(train_true, train_pred)
    cm_test = confusion_matrix(test_true, test_pred)

    fig, axes = plt.subplots(1, 2, figsize=(10,4))

    for idx, (cm, title) in enumerate(zip([cm_train, cm_test], ["Train", "Test"])):
        im = axes[idx].imshow(cm, cmap="BuGn")
        axes[idx].set_title(f"{title}")
        fig.colorbar(im, ax=axes[idx])

        tick_marks = np.arange(len(classes))
        axes[idx].set_xticks(tick_marks)
        axes[idx].set_yticks(tick_marks)
        axes[idx].set_xticklabels(classes, rotation=45, ha="right")
        axes[idx].set_yticklabels(classes)

        thresh = cm.max() / 2
        for i in range(len(classes)):
            for j in range(len(classes)):
                axes[idx].text(j, i, cm[i, j],
                               ha="center", va="center",
                               color="white" if cm[i, j] > thresh else "black")

        axes[idx].set_ylabel("True Label")
        axes[idx].set_xlabel("Predicted Label")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# =========================
# ROC CURVE (MULTI-CLASS)
# =========================
def plot_roc_curve(y_train, y_train_prob, y_test, y_test_prob, classes, save_path):
    y_train = np.array(y_train)
    y_test = np.array(y_test)
    y_train_prob = np.array(y_train_prob)
    y_test_prob = np.array(y_test_prob)

    plt.figure()
    # -------- Binary Case --------
    if (y_train_prob.ndim == 1 or y_train_prob.shape[1] == 1):

        if y_train_prob.ndim > 1:
            y_train_prob = y_train_prob.ravel()
            y_test_prob = y_test_prob.ravel()
        # Train
        fpr, tpr, _ = roc_curve(y_train, y_train_prob)
        auc_train = auc(fpr, tpr)
        plt.plot(fpr, tpr, linestyle='-', label=f"Train (AUC={auc_train:.3f})")
        # Test
        fpr, tpr, _ = roc_curve(y_test, y_test_prob)
        auc_test = auc(fpr, tpr)
        plt.plot(fpr, tpr, linestyle='--', label=f"Test (AUC={auc_test:.3f})")
    # -------- Multiclass Case --------
    else:
        num_classes = y_train_prob.shape[1]
        y_train_bin = label_binarize(y_train, classes=list(range(num_classes)))
        y_test_bin = label_binarize(y_test, classes=list(range(num_classes)))
        for i in range(num_classes):
            # Train
            fpr, tpr, _ = roc_curve(y_train_bin[:, i], y_train_prob[:, i])
            auc_train = auc(fpr, tpr)
            plt.plot(fpr, tpr, linestyle='-',
                     label=f"{classes[i]} Train (AUC={auc_train:.3f})")
            # Test
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_test_prob[:, i])
            auc_test = auc(fpr, tpr)
            plt.plot(fpr, tpr, linestyle='--',
                     label=f"{classes[i]} Test (AUC={auc_test:.3f})")
    # Random baseline
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve")
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{save_path}/roc_curve.png")
    plt.close()


# =========================
# PR CURVE (MULTI-CLASS)
# =========================


def plot_pr_curve(y_train, y_train_prob, y_test, y_test_prob, classes, save_path):
    y_train = np.array(y_train)
    y_test = np.array(y_test)
    y_train_prob = np.array(y_train_prob)
    y_test_prob = np.array(y_test_prob)

    plt.figure()
    # -------- Binary Case --------
    if (y_train_prob.ndim == 1 or y_train_prob.shape[1] == 1):
        if y_train_prob.ndim > 1:
            y_train_prob = y_train_prob.ravel()
            y_test_prob = y_test_prob.ravel()
        # Train
        precision, recall, _ = precision_recall_curve(y_train, y_train_prob)
        plt.plot(recall, precision, linestyle='-', label="Train")
        # Test
        precision, recall, _ = precision_recall_curve(y_test, y_test_prob)
        plt.plot(recall, precision, linestyle='--', label="Test")
    # -------- Multiclass Case --------
    else:
        num_classes = y_train_prob.shape[1]
        y_train_bin = label_binarize(y_train, classes=list(range(num_classes)))
        y_test_bin = label_binarize(y_test, classes=list(range(num_classes)))
        for i in range(num_classes):
            # Train
            precision, recall, _ = precision_recall_curve(
                y_train_bin[:, i], y_train_prob[:, i]
            )
            plt.plot(recall, precision, linestyle='-', label=f"{classes[i]} (Train)")
            # Test
            precision, recall, _ = precision_recall_curve(
                y_test_bin[:, i], y_test_prob[:, i]
            )
            plt.plot(recall, precision, linestyle='--', label=f"{classes[i]} (Test)")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve")
    plt.legend(loc="lower left", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{save_path}/precision_recall_curve.png")
    plt.close()

# =========================
# SAVE METRICS CSV
# =========================

def plot_metrics(df, save_path="results/classifier"):
    """
    df: pandas DataFrame
        index -> ["Train", "Test"]
        columns -> metrics (e.g., accuracy, precision, recall, f1, etc.)
    """

    os.makedirs(save_path, exist_ok=True)

    # Prepare data
    metrics = df.columns.tolist()
    x = np.arange(len(metrics))
    width = 0.35

    train_vals = df.loc["Train"].values
    test_vals = df.loc["Test"].values

    # Classic, publication-friendly colors
    train_color = "#F0371680"   # muted blue
    test_color  = "#8980EBB3"     # muted orange

    plt.figure(figsize=(8, 5))
    ax=plt.gca()
    ax.set_axisbelow(True)
    # Bars
    plt.bar(x - width/2, train_vals, width, label="Train", edgecolor='black', color=train_color)
    plt.bar(x + width/2, test_vals, width, label="Test", edgecolor='black', color=test_color)

    # Labels & ticks
    plt.xticks(x, metrics, rotation=30)
    plt.ylabel("Score")
    plt.xlabel("Metrics")
    plt.ylim(0.8, 1.03)

    # Title
    plt.title("Model Performance Comparison", fontsize=14)

    # Grid (subtle, paper style)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # Legend
    plt.legend(frameon=True,facecolor="white",edgecolor="black",framealpha=0.9,loc="lower left",fontsize=16)
    # Tight layout for papers
    plt.tight_layout()

    # Save
    out_file = os.path.join(save_path, "metrics.png")
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()

    print(f"✅ Saved plot: {out_file}")
