from pathlib import Path

import joblib
import matplotlib
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def main():
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    ARTIFACTS.mkdir(exist_ok=True)
    print(f"Train: {X_train.shape}, test: {X_test.shape}")
    print("Пропуски в train:")
    print(X_train.isna().sum())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    axes[0].hist(y_train, bins=20)
    axes[0].set(xlabel="Target", ylabel="Count", title="Target distribution")
    axes[1].scatter(X_train["bmi"], y_train, alpha=0.5)
    axes[1].set(xlabel="BMI feature", ylabel="Target", title="Feature vs target")
    correlation = X_train.corr()
    heatmap = axes[2].imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    positions = range(len(correlation.columns))
    axes[2].set_xticks(positions, correlation.columns, rotation=45)
    axes[2].set_yticks(positions, correlation.columns)
    axes[2].set_title("Pearson correlation")
    fig.colorbar(heatmap, ax=axes[2])
    fig.savefig(ARTIFACTS / "eda.png", dpi=150)
    plt.close(fig)

    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X_train, y_train)
    predictions = model.predict(X_test)
    for name, result in [("Dummy", dummy.predict(X_test)), ("Ridge", predictions)]:
        print(f"{name}: MAE={mean_absolute_error(y_test, result):.2f}, "
              f"R2={r2_score(y_test, result):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    bounds = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
    axes[0].scatter(y_test, predictions, alpha=0.6)
    axes[0].plot(bounds, bounds, linestyle="--", color="gray")
    axes[0].set(xlabel="Actual", ylabel="Predicted")
    axes[1].scatter(predictions, np.asarray(y_test) - predictions, alpha=0.6)
    axes[1].axhline(0, linestyle="--", color="gray")
    axes[1].set(xlabel="Predicted", ylabel="Residual (actual - predicted)")
    fig.savefig(ARTIFACTS / "residuals.png", dpi=150)
    plt.close(fig)

    joblib.dump(
        {
            "models": {"Dummy": dummy, "Ridge": model},
            "defaults": X_train.median().to_dict(),
        },
        ARTIFACTS / "model.joblib",
    )


if __name__ == "__main__":
    main()
