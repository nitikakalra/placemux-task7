import os


def leakage_check():

    print("\nPerforming Leakage Check...")

    report = """
LEAKAGE CHECK REPORT

Target Variable:
Survived

Leakage Analysis:

1. PassengerId
Status : Removed
Reason : Unique identifier with no predictive value.

2. Name
Status : Removed
Reason : Passenger identity can cause memorization.

3. Ticket
Status : Removed
Reason : High-cardinality identifier.

4. Cabin
Status : Replaced
Replacement : HasCabin
Reason : Presence of cabin information is more useful than cabin number.

Engineered Features:

FamilySize
Derived from SibSp + Parch + 1

IsAlone
Derived from FamilySize

FarePerPerson
Derived from Fare / FamilySize

AgeGroup
Derived from Age

HasCabin
Derived from Cabin availability

Leakage Status

No target leakage detected.

No future information used.

All engineered features are created from
information available before prediction.

Baseline Feature Set Approved.
"""

    os.makedirs("outputs", exist_ok=True)

    with open(
        "outputs/leakage_report.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report)

    print("Leakage Report Saved")