
import pandas as pd
from src.preprocessing import prepare_data

import matplotlib.pyplot as plt
from pathlib import Path


def main():
    # Get the training data
    X_train, _, _, y_train, _, _, _, feature_names = prepare_data()

    # Create a DataFrame
    train_df = pd.DataFrame(X_train, columns=feature_names)
    train_df["good_quality"] = y_train.to_numpy()

    # Calculate correlations
    correlations = train_df.corr()["good_quality"]
    correlations = correlations.drop("good_quality")

    # Sort by the strongest correlations
    correlations = correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    )

    print("\nCorrelation with Wine Quality:")
    print(correlations.round(3))

    # Show the top 5 strongest correlations
    print("\nTop 5 Correlations:")
    print(correlations.head(5).round(3))


    # Create correlation heatmap
    corr_matrix = train_df.corr()

    plt.figure(figsize=(12, 10))
    plt.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")

    # Add feature names
    labels = corr_matrix.columns
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)

    plt.title("Wine Quality Correlation Heatmap")
    plt.tight_layout()

    # Save the image
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    plt.savefig(output_dir / "correlation_heatmap.png", dpi=200)
    plt.close()

    print("\nHeatmap saved successfully!")




if __name__ == "__main__":
    main()
