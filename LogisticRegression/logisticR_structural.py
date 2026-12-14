import matplotlib
matplotlib.use('TkAgg')  # Forces PyCharm to open a standard plot window

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report


# =====================================================
# 1. LOAD AND PREPARE THE DATA
# =====================================================
print("--- 1. Loading Column Data ---")
# Load the Iris dataset directly from Scikit-Learn
#iris = datasets.load_iris()
cop = pd.read_excel('c:/Users/Тест/Documents/data.xlsx')

# Select TWO features for easy visualization (Petal Length and Petal Width)
# Column 2 = Petal Length, Column 3 = Petal Width
#X = iris.data[:, [2, 3]]
#y = iris.target

X = cop.iloc[:, [0, 5]].values  # Using Diameter and Effective length
y = cop.iloc[:, 7 ].values


print('Class labels:', np.unique(y))
#print('Original class names:', iris.target_names)

labels = sorted(cop['Column_type'].unique()) 

# =====================================================
# 2. TRAIN-TEST SPLIT
# =====================================================
print("\n--- 2. Train-Test Split ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1, stratify=y
)

# =====================================================
# 3. FEATURE STANDARDIZATION
# =====================================================
print("\n--- 3. Standardization ---")
sc = StandardScaler()
sc.fit(X_train)
X_train_std = sc.transform(X_train)
X_test_std = sc.transform(X_test)

# =====================================================
# 4. TRAINING LOGISTIC REGRESSION
# =====================================================
print("\n--- 4. Training Logistic Regression ---")
# C=100.0 means weak regularization
lr = LogisticRegression(C=100.0, solver='lbfgs', random_state=1)
lr.fit(X_train_std, y_train)

# =====================================================
# 5. PROBABILITY ESTIMATES & EVALUATION (From PDF)
# =====================================================
print("\n--- 5. Evaluation ---")
y_pred = lr.predict(X_test_std)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.3f}')

print("\nClassification Report:")
print(classification_report(y_test, y_pred, labels=labels))

# Get class probabilities for first three test examples
print("\n--- Class Probabilities (First 3 Examples) ---")
probabilities = lr.predict_proba(X_test_std[:3, :])
print(probabilities)

# Get predicted class labels for first three test examples
class_predictions = lr.predict(X_test_std[:3, :])
print("\n--- Class Predictions (First 3 Examples) ---")
print(class_predictions)

# Predict single example (requires reshaping)
single_prediction = lr.predict(X_test_std[0, :].reshape(1, -1))
print("\n--- Single Prediction (First Example) ---")
print(single_prediction)

# Verify probability sums to 1
print("\n--- Verify Probability Sums to 1 ---")
print(probabilities.sum(axis=1))

# =====================================================
# 5a. Visualize Confusion Matrix and Classification
# =====================================================

labels = sorted(cop['Column_type'].unique())
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(cmap='Blues')
plt.title('Confusion Matrix - Geometric Features')
plt.show()

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=labels,
    zero_division=0
))

# =====================================================
# 6. VISUALIZATION FUNCTION
# =====================================================
def plot_decision_regions(X, y, classifier, test_idx=None, resolution=0.02):
    markers = ('o', 's', '^', 'v', '<')
    colors = ('red', 'blue', 'lightgreen', 'gray', 'cyan')
    cmap = ListedColormap(colors[:len(np.unique(y))])

    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution),
                           np.arange(x2_min, x2_max, resolution))

     # predict the class for every point on the grid
    lab = classifier.predict(
        np.array([xx1.ravel(), xx2.ravel()]).T
        )
    
        # Convert string labels into numerical values for plotting
    class_to_num = {
        label: idx for idx, label in enumerate(classifier.classes_)
        }
    
    lab_numeric = np.array([class_to_num[label] for label in lab])
    
        # Restore the grid shape
    lab_numeric = lab_numeric.reshape(xx1.shape)
    
        # Plot the decision regions
    plt.contourf(xx1, xx2, lab_numeric, alpha=0.3, cmap=cmap)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())

    for idx, cl in enumerate(np.unique(y)):
        plt.scatter(x=X[y == cl, 0], y=X[y == cl, 1],
                    alpha=0.8, c=colors[idx],
                    marker=markers[idx],
                    label=f'{labels[idx]}',
                    edgecolor='black')

    if test_idx:
        X_test, y_test = X[test_idx, :], y[test_idx]
        plt.scatter(X_test[:, 0], X_test[:, 1],
                    c='none', edgecolor='black', alpha=1.0,
                    linewidth=1, marker='o', s=100, label='Test set')

# =====================================================
# 7. GENERATE THE PLOT
# =====================================================
print("\n--- 6. Generating Plot ---")

X_combined_std = np.vstack((X_train_std, X_test_std))
y_combined = np.hstack((y_train, y_test))

plt.figure(figsize=(10, 6))

plot_decision_regions(X=X_combined_std,
                      y=y_combined,
                      classifier=lr,
                      test_idx=range(len(X_train_std), len(X_combined_std)))

plt.xlabel('Petal length [standardized]')
plt.ylabel('Petal width [standardized]')
plt.legend(loc='upper left')
plt.title('Logistic Regression on Column Dataset')
plt.tight_layout()
plt.show()