import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler


def main():
    df = pd.read_csv("steam 2.csv")

    print(df.head())
    print(df.columns)



    df = df[(df["positive_ratings"] + df["negative_ratings"]) > 0 ]

    df["ratio"] = df["positive_ratings"] / (df["positive_ratings"] + df["negative_ratings"])

    df["high_rating"] = (df["ratio"] >= 0.8).astype(int)

    df["total_reviews"] = df['positive_ratings'] + df['negative_ratings']



    features = df[["price", "average_playtime", "total_reviews"]]

    target = df["high_rating"]

    scaler = StandardScaler()

    x_scaled = scaler.fit_transform(features)



    X_Train, X_Test, Y_Train, Y_Test = train_test_split(
        x_scaled, target, test_size=0.2, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_Train, Y_Train)

    predictions = model.predict(X_Test)
    print("Accuracy: ", accuracy_score(Y_Test, predictions))
    print(classification_report(Y_Test, predictions))


    #Finding 5 wrong predictions
    results = pd.DataFrame(X_Test, columns=["price","average_playtime", "total_reviews"])
    results['actual'] = Y_Test.values
    results['predicted'] = predictions

    wrong = results[results['actual'] != results['predicted']]
    print(wrong.head(5))


    return


if __name__ == "__main__":
    main()
