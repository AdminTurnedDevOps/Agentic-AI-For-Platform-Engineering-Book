# Build a Model - Simple Machine Learning Example

This example demonstrates the fundamental concept of **Models** in AI, designed specifically for Platform Engineers who are new to AI concepts.

## What is a Model?

A **Model** is a program that learns patterns from data and makes predictions based on those patterns. Think of it like teaching a system to make decisions based on examples, rather than programming explicit rules.

## The Example: Support Ticket Priority Classifier

This example builds a model that automatically classifies support tickets by priority (Low, Medium, High) based on:
- Number of affected users
- System load percentage
- Error count in the last hour
- Time since last deployment

This is the kind of task an AI agent might perform to help platform engineers triage issues automatically.

## Prerequisites

Install scikit-learn (a popular machine learning library):

```bash
pip install scikit-learn numpy
```

## Running the Example

```bash
python simple_model.py
```

## What Happens Step-by-Step

### 1. **Prepare Data**
The model needs training data - examples of past tickets with known priorities.

### 2. **Split Data**
We divide data into:
- **Training set**: Data the model learns from (70%)
- **Test set**: Data used to verify accuracy (30%)

### 3. **Train the Model**
```python
model = RandomForestClassifier()
model.fit(X_train, y_train)
```
The model analyzes the training examples and learns what patterns indicate high vs. low priority.

### 4. **Evaluate**
We test the model on data it hasn't seen before to check accuracy.

### 5. **Make Predictions** (Inference)
The trained model can now classify new tickets automatically:
```python
prediction = model.predict([new_ticket_data])
```

## Key Concepts for Platform Engineers

### Training vs. Inference
- **Training**: Teaching the model with labeled examples (happens once or periodically)
- **Inference**: Using the trained model to make predictions (happens continuously in production)

### Why This Matters for Agentic AI
AI agents use models to make decisions autonomously. For example:
- Automatically routing tickets to the right team
- Deciding when to scale infrastructure
- Detecting anomalies in system metrics
- Prioritizing deployment rollbacks

### Traditional ML vs. Deep Learning
This example uses **traditional machine learning** (Random Forest):
- ✓ Simple and lightweight
- ✓ Great for structured data (tables, metrics)
- ✓ Fast to train
- ✓ Easy to deploy

**Deep Learning** (PyTorch, TensorFlow) is used for:
- Image recognition
- Natural language processing
- Speech recognition
- Complex unstructured data

For most platform engineering use cases, traditional ML (like this example) is sufficient and more practical.

## How to Extend This Example

Try modifying the code to:
1. Add more features (e.g., service type, time of day)
2. Collect real data from your ticketing system
3. Add more priority levels
4. Experiment with different models (try `DecisionTreeClassifier` or `LogisticRegression`)

## Resources

- [scikit-learn Documentation](https://scikit-learn.org/)
- [Machine Learning Glossary](https://developers.google.com/machine-learning/glossary)

---

**Next Steps**: In the following chapters, you'll learn how AI agents use models like this to make autonomous decisions in platform engineering workflows.
