# Customer Churn Prediction Using Artificial Neural Network (ANN)

## 1. Project Overview

This project focuses on predicting whether a bank customer is likely to leave the bank (churn) using an Artificial Neural Network (ANN) built with TensorFlow and Keras.

Customer churn prediction helps banks identify customers who may leave their services so that appropriate customer-retention strategies can be implemented.

The project follows a complete machine learning workflow, starting from data preprocessing and baseline ANN development, followed by experimentation with optimization techniques, hyperparameter tuning, final model selection, evaluation, and prediction on new customer data.

## 2. Objectives

- Understand and preprocess customer churn data.
- Build a baseline Artificial Neural Network.
- Evaluate the baseline model using classification metrics.
- Experiment with techniques to improve model performance.
- Compare different ANN architectures and hyperparameters.
- Select the best-performing model based on evaluation results.
- Save and reload the trained model and fitted scaler.
- Predict churn probability for a new customer.

## 3. Dataset Description

**Dataset:** Churn_Modelling.csv

**Number of records:** 10,000

**Target variable:** `Exited`

The dataset contains customer information such as credit score, geography, gender, age, tenure, bank balance, number of products, credit card ownership, active membership, and estimated salary.

### Target variable

| Value | Meaning |
|---|---|
| 0 | Customer stayed with the bank |
| 1 | Customer exited the bank |

### Target distribution

| Customer category | Number of records | Percentage |
|---|---:|---:|
| Stayed (0) | 7,963 | 79.63% |
| Exited (1) | 2,037 | 20.37% |

The dataset is imbalanced because the number of customers who stayed is considerably higher than the number who exited.

## 4. Data Preprocessing

The following preprocessing steps were performed:

1. **Data inspection:** Examined the dataset structure, columns, data types, and missing values.
2. **Irrelevant column removal:** Removed `RowNumber`, `CustomerId`, and `Surname` because they were not used as predictive features.
3. **Categorical encoding:** Applied one-hot encoding to `Geography` and `Gender` using `pd.get_dummies()`.
4. **Feature-target separation:** Separated the independent features from the target variable `Exited`.
5. **Train-test split:** Split the dataset into 80% training data and 20% testing data.
6. **Feature scaling:** Applied `StandardScaler` to standardize the numerical input features.

The scaler was fitted only on the training data and then used to transform both training and testing data to prevent data leakage.

**Final input features:** 11

## 5. Baseline ANN Model

A simple Artificial Neural Network was developed as the baseline model.

### Architecture

- Input layer: 11 features
- Hidden layer 1: 3 neurons, ReLU activation
- Hidden layer 2: 3 neurons, ReLU activation
- Output layer: 1 neuron, Sigmoid activation

### Model configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss function | Binary Crossentropy |
| Metric | Accuracy |
| Epochs | 25 |
| Validation split | 20% |

The sigmoid activation function in the output layer generates a probability between 0 and 1 for the positive class (customer churn).

### Baseline evaluation

The baseline model was evaluated using a confusion matrix and classification metrics.

| Metric | Baseline |
|---|---:|
| Accuracy | 82.20% |
| Precision | 59.11% |
| Recall | 30.53% |
| F1-score | 40.27% |
| ROC-AUC | 0.6268 |

The baseline model achieved reasonable accuracy but had relatively low recall. This indicated that it was missing a significant number of customers who actually exited the bank.

Since identifying customers likely to churn is important, further optimization was required.

## 6. Model Optimization and Experimentation

Different techniques were tested to improve the baseline ANN model and understand their impact on performance.

### Experiment 1: Class Weight Adjustment

Class weights were introduced to give more importance to the minority class (customers who exited).

**Observation:** The experiment did not improve recall compared with the initial baseline run. Class weighting alone was not sufficient to solve the problem.

### Experiment 2: Threshold Tuning

The default classification threshold of 0.5 was adjusted to understand the trade-off between precision and recall.

Different thresholds were tested, including 0.3, 0.4, and 0.7.

**Observation:**
- Lower thresholds increased recall but also increased false positives.
- Higher thresholds improved precision but missed more actual churners.

This demonstrated the importance of selecting a threshold according to the business objective.

### Experiment 3: Early Stopping

EarlyStopping was introduced to monitor validation loss during training.

Configuration:
- Monitor: `val_loss`
- Patience: 5
- Restore best weights: True
- Maximum epochs: 125 in the initial experiment

**Observation:** Training stopped when validation loss stopped improving, and the best-performing weights were restored.

### Experiment 4: Dropout Regularization

Dropout with a rate of 0.2 was introduced after the hidden layers.

**Observation:** Dropout helped explore regularization, but the model's classification performance depended strongly on the selected threshold.

### Experiment 5: L1 Regularization

L1 regularization was applied to the hidden layers with a regularization factor of 0.001.

**Observation:** The experiment improved precision and F1-score compared with the baseline.

### Experiment 6: L2 Regularization

L2 regularization was applied to the hidden layers with a factor of 0.001.

**Observation:** L2 regularization provided a better balance between precision and recall than some earlier experiments.

## 7. Hyperparameter Tuning

Different model configurations were tested to understand how architectural and training parameters affect ANN performance.

The following experiments were conducted:

- Increasing the number of neurons in hidden layers.
- Increasing the number of hidden layers.
- Changing batch size.
- Experimenting with learning rates.
- Testing different optimizers, including Adam, RMSprop, and SGD with Momentum.
- Combining promising configurations.
- Applying L2 regularization to the improved architecture.

### Combined experiments

| Candidate | Configuration | F1-score | ROC-AUC |
|---|---|---:|---:|
| Candidate 1 | Increased neurons | 56.21% | 0.7085 |
| Candidate 2 | Increased neurons + batch size 16 | 56.84% | 0.7127 |
| Candidate 3 | Increased neurons + batch size 16 + L2 | 57.75% | 0.7184 |

Candidate 3 achieved the highest F1-score among these combined experiments.

It was selected as the promising configuration for the final model development.

## 8. Final ANN Model

Based on the experiments, the final ANN architecture was developed using increased hidden-layer neurons, L2 regularization, and EarlyStopping.

### Final architecture

| Layer | Configuration |
|---|---|
| Input layer | 11 features |
| Hidden layer 1 | 16 neurons, ReLU |
| Hidden layer 2 | 16 neurons, ReLU |
| Output layer | 1 neuron, Sigmoid |

L2 regularization with a factor of 0.001 was applied to both hidden layers.

### Final model configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss function | Binary Crossentropy |
| Batch size | 16 |
| Maximum epochs | 100 |
| EarlyStopping monitor | Validation loss |
| Patience | 5 |
| Restore best weights | True |
| Classification threshold | 0.5 |

### EarlyStopping result

- Best epoch: 35
- Best validation loss: approximately 0.35249

EarlyStopping prevented unnecessary training and restored the weights from the best validation-loss epoch.

## 9. Final Model Evaluation

The final model was evaluated on the test dataset using the same evaluation approach as the baseline model.

### Confusion matrices

**Baseline model**

```text
[[1524   83]
 [ 273  120]]
```

**Final ANN model**

```text
[[1530   77]
 [ 205  188]]
```

### Performance comparison

| Evaluation Metric | Baseline Model | Final ANN Model |
|---|---:|---:|
| Accuracy | 82.20% | 85.90% |
| Precision | 59.11% | 70.94% |
| Recall | 30.53% | 47.84% |
| F1-score | 40.27% | 57.14% |
| ROC-AUC | 0.6268 | 0.8581 |

### Key observations

- Accuracy improved from 82.20% to 85.90%.
- Precision improved from 59.11% to 70.94%.
- Recall improved from 30.53% to 47.84%.
- F1-score improved from 40.27% to 57.14%.
- ROC-AUC improved from 0.6268 to 0.8581.

The final model identified 188 actual churners compared with 120 identified by the baseline model.

It also reduced false negatives from 273 to 205.

**Conclusion:** The final ANN model demonstrated better overall classification performance than the baseline model, particularly in identifying customers who were likely to leave the bank.

## 10. Saving the Trained Model and Scaler

After finalizing the model, both the trained ANN and the fitted StandardScaler were saved for future use.

```python
import joblib

# Save trained ANN model
final_model.save("customer_churn_model.keras")

# Save fitted scaler
joblib.dump(scale, "scaler.pkl")
```

The saved files allow the model to be reused without training it again.

## 11. Loading the Saved Model

The saved ANN model and scaler were loaded to verify that they could be reused for predictions.

```python
import tensorflow as tf
import joblib

# Load ANN model
loaded_model = tf.keras.models.load_model(
    "customer_churn_model.keras"
)

# Load fitted scaler
loaded_scaler = joblib.load("scaler.pkl")
```

## 12. Prediction on a New Customer

A new customer record was created manually to test the trained model.

Example customer information:

- Credit Score: 650
- Age: 35
- Tenure: 5 years
- Balance: 50,000
- Number of Products: 2
- Has Credit Card: Yes
- Active Member: Yes
- Estimated Salary: 75,000
- Geography: France
- Gender: Female

The categorical values were encoded using the same feature structure used during training.

The new customer data was transformed using the previously fitted scaler.

```python
new_customer_scaled = loaded_scaler.transform(new_customer)

probability = loaded_model.predict(
    new_customer_scaled
)[0][0]

if probability >= 0.5:
    print("Customer is likely to leave the bank.")
else:
    print("Customer is likely to stay with the bank.")

print("Churn Probability:", probability)
```

### Sample prediction result

```text
Customer is likely to stay with the bank.
Churn Probability: 0.039677866
```

The model estimated approximately 3.97% churn probability for this sample customer.

**Important:** This is an individual customer's predicted probability, not the model's overall accuracy. The prediction is an estimate and does not guarantee the customer's future behavior.

## 13. Key Learnings

Through this project, I gained practical experience in:

- Understanding and preprocessing a real-world classification dataset.
- Building an Artificial Neural Network using TensorFlow and Keras.
- Understanding forward propagation and model training.
- Applying feature scaling and categorical encoding.
- Evaluating classification models using precision, recall, F1-score, confusion matrix, and ROC-AUC.
- Understanding class imbalance and threshold tuning.
- Experimenting with L1 and L2 regularization and Dropout.
- Applying EarlyStopping to control training.
- Performing hyperparameter tuning and comparing model configurations.
- Saving and loading trained models and preprocessing objects.
- Performing predictions on new customer data.

## 14. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow
- Keras
- Joblib
- Google Colab / Jupyter Notebook/vs code



The dataset should be included only if its distribution terms permit redistribution.

## 15. Future Improvements

- Experiment with more advanced ANN architectures.
- Improve recall while maintaining an acceptable precision level.
- Select the classification threshold using validation data based on business requirements.
- Build an interactive interface for customer churn predictions.
- Deploy the trained model as a web application or API.
- Monitor model performance on new customer data.

## 16. Conclusion

This project demonstrates the complete development workflow of an Artificial Neural Network for customer churn prediction.

Starting with a simple baseline ANN, multiple optimization and regularization techniques were explored. Different architectures and hyperparameters were compared to identify a stronger model.

The final model achieved 85.90% accuracy, 57.14% F1-score, and 0.8581 ROC-AUC on the test dataset.

Finally, the trained ANN model and fitted scaler were saved, reloaded, and successfully used to predict the churn probability of a new customer.

This project provided practical experience in ANN development, model optimization, evaluation, and inference using TensorFlow and Keras.
