"""Classification metrics and confusion matrix on held-out digits."""
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

def main():
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=7)
    model = RandomForestClassifier(n_estimators=200, random_state=7).fit(Xtr, ytr)
    pred = model.predict(Xte)
    print(classification_report(yte, pred, digits=3))
    print("Confusion matrix shape:", confusion_matrix(yte, pred).shape)

if __name__ == "__main__":
    main()
