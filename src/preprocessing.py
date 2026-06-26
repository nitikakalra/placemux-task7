import pandas as pd


def load_dataset(file_path):
    """Load dataset"""
    try:
        df = pd.read_csv(file_path)
        print("Dataset Loaded Successfully")
        print(f"Shape : {df.shape}\n")
        return df
    except FileNotFoundError:
        print("Error: Dataset file not found.")
        exit()


def validate_dataset(df):
    """Check required columns"""

    required_columns = [
        "PassengerId",
        "Survived",
        "Pclass",
        "Name",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Ticket",
        "Fare",
        "Cabin",
        "Embarked",
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        print(f"Missing Columns: {missing_columns}")
        exit()

    print("Dataset Validation Passed")


def check_target(df):
    """Validate target column"""

    print("\nChecking Target Definition...")

    if "Survived" not in df.columns:
        print("Target column not found.")
        exit()

    if df["Survived"].isnull().sum() > 0:
        print("Missing target values found.")
        exit()

    unique_values = sorted(df["Survived"].unique())

    if unique_values != [0, 1]:
        print("Target is not binary.")
        exit()

    print("Target Verified Successfully")


def preprocess_data(df):
    """Handle missing values"""

    print("\nHandling Missing Values...")

    print(df.isnull().sum())

    df["Age"] = df["Age"].fillna(df["Age"].median())

    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    print("\nMissing Values Handled Successfully")

    return df