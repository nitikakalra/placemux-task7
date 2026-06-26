import pandas as pd
from sklearn.preprocessing import LabelEncoder


def engineer_features(df):

    print("\nEngineering Features...")

    # Family Size
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    # Is Alone
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Fare Per Person
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

    # Has Cabin
    df["HasCabin"] = df["Cabin"].notnull().astype(int)

    # Age Groups
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[0, 12, 18, 60, 100],
        labels=[0, 1, 2, 3]
    )

    # Encode Sex
    le = LabelEncoder()
    df["Sex"] = le.fit_transform(df["Sex"])

    # Encode Embarked
    df["Embarked"] = le.fit_transform(df["Embarked"])

    print("Feature Engineering Completed")

    return df