import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#importing the tools to split and prepare the data and to built and train the model
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.multioutput import MultiOutputClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
#getting the folder so we can access the data and save the outputs
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#Loading our team private sensor dataset
PRIVATE_CSV = os.path.join(BASE_DIR, "private_data", "our_team_sensor_logger_final.csv")
#Creating a separate folder to keep all the results and graphs from Scenario 2
OUT_DIR = os.path.join(BASE_DIR, "outputs_scenario2")
os.makedirs(OUT_DIR, exist_ok=True)
#These are the 14 activities and phone related situations we want our model to recognise
LABELS = [
    "SITTING", "WALKING", "RUNNING", "SLEEPING", "IN_CLASS", "IN_A_CAR",
    "AT_HOME", "PHONE_IN_POCKET", "SURFING_THE_INTERNET", "COMPUTER_WORK",
    "AT_SCHOOL", "PHONE_IN_HAND", "PHONE_IN_BAG", "PHONE_ON_TABLE"
]
#We don't need time or user identification details for training so we exclude these columns from the input data
IGNORE_COLS = {"datetime", "timestamp", "time", "seconds_elapsed", "date", "recording_time", "participant", "user", "uuid"}
#First we check that our private dataset is available in the correct folder
assert os.path.exists(PRIVATE_CSV), f"Missing file: {PRIVATE_CSV}"
#Reading the CSV file so we can start working with the sensor data
df = pd.read_csv(PRIVATE_CSV)
#Finding the activity label columns in our dataset
#Some columns may have a "label:" prefix, so we check both formats
label_cols = [f"label:{l}" if f"label:{l}" in df.columns else l for l in LABELS]
#Keeping only the labels that are actually available in the dataset
label_cols = [c for c in label_cols if c in df.columns]
#Removing "label:" from the names to make them easier to display in our graphs
clean_names = [c.replace("label:", "") for c in label_cols]
#Selecting the numerical sensor readings that the model will learn from
#We exclude the labels, time-related information and other unnecessary columns
feature_cols = [
    c for c in df.columns
    if c not in IGNORE_COLS and c not in label_cols and not c.startswith("label:")
    and pd.api.types.is_numeric_dtype(df[c])
]
#X represents the sensor data that we give to the model as input
X = df[feature_cols]
#Y represents the activities and situations that we want the model to predict
#If any label is missing, we treat it as 0 before converting the values to integers
Y = df[label_cols].fillna(0).astype(int)
#Splitting our dataset into two parts:
#80% will be used to train the model, while the remaining 20% will test its performance
#We use random_state=42 so that we get the same split every time we run the code
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20, random_state=42)
#Creating our Decision Tree model for predicting multiple activities at the same time
model = make_pipeline(
    #Some sensor readings may be missing, so we replace them with the median value
    SimpleImputer(strategy="median"),
    #MultiOutputClassifier allows us to predict all 14 labels
    #It trains a separate Decision Tree for each activity or situation
    MultiOutputClassifier(DecisionTreeClassifier(random_state=42))
)
#Training the model using 80% of our private dataset
model.fit(X_train, Y_train)
#After training, we use the remaining 20% to see what the model can predict
Y_pred = model.predict(X_test)
#Now we compare the model's predictions with the actual results
#This helps us understand how well our model performs
metrics = {
    "Scenario": "Scenario 2: Private Only (80/20)",
    "Member": "Ahmad",
    "Model": "Decision Tree",
    #Measures how many individual label predictions were correct overall
    "Label_Accuracy": round(float((Y_test.values == Y_pred).mean()), 4),
    #Measures how often the model predicted every label correctly for a sample
    "Exact_Subset_Accuracy": round(float(accuracy_score(Y_test, Y_pred)), 4),
     #Shows how many of the positive predictions made by the model were correct
    "Precision": round(float(precision_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
    #Shows how many of the actual positive labels the model successfully identified
    "Recall": round(float(recall_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
     #Combines precision and recall into one overall performance score
    "Micro_F1": round(float(f1_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
}
#Putting all the evaluation results into a table
res_df = pd.DataFrame([metrics])
#Saving the results as a CSV file so we can use them later for comparison
res_df.to_csv(os.path.join(OUT_DIR, "Scenario2_Results_Ahmad_DecisionTree.csv"), index=False)
#Printing the results so we can see the model's performance
print("\n=== Scenario 2 Results (Ahmad - Decision Tree) ===")
print(res_df.to_string(index=False))

# Chart 1: Overall Metrics
#Creating our first graph to compare the overall performance metrics
metric_keys = ["Label_Accuracy", "Exact_Subset_Accuracy", "Precision", "Recall", "Micro_F1"]
plt.figure(figsize=(8, 5))
#Drawing a bar for each evaluation metric
bars = plt.bar(metric_keys, [metrics[k] for k in metric_keys], color="#2563EB")
#Keeping the score scale between 0 and 1
plt.ylim(0, 1.05)
plt.title("Scenario 2 (Private Only 80/20) - Ahmad (Decision Tree)")
plt.ylabel("Score")
plt.xticks(rotation=15)
#Adding the actual score above each bar to make the graph easier to understand
for b in bars:
    plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center")
    #Adjusting the layout and saving our first graph
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Scenario2_Metrics_Ahmad_DecisionTree.png"), dpi=200)
plt.close()

# Chart 2: Per-Label F1
#Creating our second graph to check how well the model predicts each label individually

#Calculating the F1-score separately for every activity and phone-related label
per_label_f1 = [f1_score(Y_test.iloc[:, i], Y_pred[:, i], zero_division=0) for i in range(len(label_cols))]
plt.figure(figsize=(10, 6))
#Using a horizontal bar chart so all 14 label names are easier to read
plt.barh(clean_names, per_label_f1, color="#0D9488")
plt.xlim(0, 1.05)
plt.xlabel("F1 Score")
plt.title("Scenario 2 Per-Label F1 - Ahmad (Decision Tree)")
#Adjusting the graph and saving it as an image
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Scenario2_PerLabel_Ahmad_DecisionTree.png"), dpi=200)
plt.close()
#Finally confirming where all three output files have been saved
print(f"\nSaved all 3 outputs to: {OUT_DIR}")