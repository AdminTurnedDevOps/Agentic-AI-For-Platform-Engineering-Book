"""
Simple Machine Learning Model Example
======================================
This example demonstrates the basics of building and using a model
for Platform Engineers learning about AI concepts.

Scenario: An AI agent needs to classify support tickets by priority
to help platform engineers triage issues automatically.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np


def create_sample_data():
    """
    Create sample training data for ticket classification.

    Features represent:
    - Number of affected users
    - System load (%)
    - Error count in last hour
    - Time since last deployment (hours)
    """
    # Sample data: [users_affected, system_load, errors, hours_since_deploy]
    X = np.array([
        [100, 85, 50, 2],    # High priority
        [10, 45, 5, 48],     # Low priority
        [500, 90, 100, 1],   # High priority
        [5, 30, 2, 72],      # Low priority
        [200, 80, 75, 3],    # High priority
        [15, 50, 8, 36],     # Low priority
        [50, 70, 30, 12],    # Medium priority
        [300, 88, 80, 2],    # High priority
        [8, 35, 3, 60],      # Low priority
        [150, 75, 40, 6],    # High priority
    ])

    # Labels: 0 = Low, 1 = Medium, 2 = High priority
    y = np.array([2, 0, 2, 0, 2, 0, 1, 2, 0, 2])

    return X, y


def main():
    print("=" * 60)
    print("Building a Simple Machine Learning Model")
    print("=" * 60)

    # Step 1: Prepare the data
    print("\n1. Creating sample support ticket data...")
    X, y = create_sample_data()
    print(f"   Created {len(X)} training examples")

    # Step 2: Split data into training and test sets
    print("\n2. Splitting data into training and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    print(f"   Training set: {len(X_train)} examples")
    print(f"   Test set: {len(X_test)} examples")

    # Step 3: Create and train the model
    print("\n3. Training the model...")
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    print("   ✓ Model trained successfully!")

    # Step 4: Evaluate the model
    print("\n4. Evaluating model accuracy...")
    accuracy = model.score(X_test, y_test)
    print(f"   Model accuracy: {accuracy * 100:.1f}%")

    # Step 5: Use the model to make predictions
    print("\n5. Using the model to predict priority for new tickets...")
    print("-" * 60)

    # New ticket examples
    new_tickets = [
        [250, 82, 65, 4],    # Should be High priority
        [12, 40, 6, 50],     # Should be Low priority
    ]

    priority_labels = {0: "Low", 1: "Medium", 2: "High"}

    for i, ticket in enumerate(new_tickets, 1):
        prediction = model.predict([ticket])[0]
        priority = priority_labels[prediction]

        print(f"\nNew Ticket #{i}:")
        print(f"  - Users affected: {ticket[0]}")
        print(f"  - System load: {ticket[1]}%")
        print(f"  - Errors: {ticket[2]}")
        print(f"  - Hours since deploy: {ticket[3]}")
        print(f"  → Predicted Priority: {priority}")

    print("\n" + "=" * 60)
    print("Key Takeaways:")
    print("=" * 60)
    print("✓ Models learn patterns from training data")
    print("✓ Training = teaching the model with examples")
    print("✓ Inference = using the model to make predictions")
    print("✓ Agents can use models to make automated decisions")
    print("=" * 60)


if __name__ == "__main__":
    main()
