import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


def main():
    cancer = load_breast_cancer()
    x = cancer.data
    y = cancer.target

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    print("Cancer Classification Model")
    print("---------------------------")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print()

    cm = confusion_matrix(y_test, y_pred)

    print("Confusion Matrix:")
    print(cm)
    print()

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=cancer.target_names,
    )
    display.plot(cmap="Blues")
    plt.title("Cancer Classification Confusion Matrix")
    plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Confusion matrix saved as confusion_matrix.png")
    print()

    print("Class labels:")
    print("0 =", cancer.target_names[0])
    print("1 =", cancer.target_names[1])
    print()

    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=cancer.target_names))


if __name__ == "__main__":
    main()
