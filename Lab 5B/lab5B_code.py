from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

# TODO 1: Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Flower species:", iris.target_names)

# TODO 2: Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Number of training samples:", X_train.shape[0])
print("Number of test samples:", X_test.shape[0])

# TODO 3: Create and train the default decision tree
classifier = DecisionTreeClassifier()
classifier.fit(X_train, y_train)

# TODO 4: Predict the test labels
prediction = classifier.predict(X_test)

print("Predicted samples:", prediction)
print("Actual samples:", y_test)

# TODO 5: Calculate accuracy and macro F1-score
accuracy = accuracy_score(y_test, prediction)
f1_value = f1_score(y_test, prediction, average="macro")

correct = (y_test == prediction).sum()
print("Test samples classified correctly:", correct)
print("Accuracy score:", accuracy, "F1 score:", f1_value) 
# F1 = 2*Precision*Recall/(Precision + Recall) 
# Precision is correctly identified as A divided by correctly identified as A and incorrectly identified as A.
# Recall is correctly identified as A divided by correctly identified as A and not correctly identified as A but is A.
# This gives a harmonic mean

# TODO 6: Repeat the experiment with max_depth=1 and max_depth=3

# Testing with max depth 1

classifier1 = DecisionTreeClassifier(max_depth=1)
classifier1.fit(X_train, y_train)

prediction1 = classifier1.predict(X_test)

accuracy1 = accuracy_score(y_test, prediction1)
f1_value1 = f1_score(y_test, prediction1, average="macro")

# Testing with max depth 3

classifier3 = DecisionTreeClassifier(max_depth=3)
classifier3.fit(X_train, y_train)

prediction3 = classifier3.predict(X_test)

accuracy3 = accuracy_score(y_test, prediction3)
f1_value3 = f1_score(y_test, prediction3, average="macro") 

# Compare the results
print("Accuracy using no max depth:", accuracy)
print("Accuracy using max depth 1:", accuracy1)
print("Accuracy using max depth 3:", accuracy3)
print("F1 score using no max depth:", f1_value)
print("F1 score using max depth 1:", f1_value1)
print("F1 score using max depth 3:", f1_value3)