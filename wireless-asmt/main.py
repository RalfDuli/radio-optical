#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[1]:


# Importing dependencies

import sys
print(sys.executable)
print(sys.version)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme()

import time
import os
import copy
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset

import cupy as cp
import cudf

from cuml.model_selection import train_test_split
from cuml.ensemble import RandomForestClassifier
from cuml.neighbors import KNeighborsClassifier
from cuml.linear_model import LogisticRegression
from cuml.preprocessing import StandardScaler, OrdinalEncoder, LabelEncoder
from cuml.preprocessing import PolynomialFeatures

from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from statsmodels.tsa.arima.model import ARIMA

RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
pl.seed_everything(RANDOM_SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("PyTorch:", torch.__version__)
print("Lightning:", pl.__version__)
print("Device:", DEVICE)
print("Seed:", RANDOM_SEED)


# In[2]:


# Loading the data into a Pandas dataframe
import pandas as pd
import os

DATA_PATH = './split_by_session'

all_files = os.listdir(DATA_PATH)
dataframes = []
for file in all_files:
    if file.endswith(".csv"):
        file_path = os.path.join(DATA_PATH, file)
        temp_df = pd.read_csv(file_path, delimiter=";")
        dataframes.append(temp_df)
df = pd.concat(dataframes, ignore_index=True)
df = cudf.from_pandas(df)
df


# In[3]:


# Describe the dataset and its properties

print('========DF INFO========')
df.info()

print('========STATISTICAL SUMMARY========')
print(df.describe())

print('========CHECK FOR MISSING VALUES========')
missing = df.isnull().sum()
if (missing > 0).any():
    print(f"\nMissing values detected:")
    print(missing[missing > 0])
else:
    print(f"\nNo missing values detected")


print('========FEATURES========')
numerical_features = df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns
categorical_features = df.select_dtypes(include=['object']).columns

print(f"    Numerical features: {len(numerical_features)}")
print(f"    Categorical features: {len(categorical_features)}")
print(f"    Categorical columns: {list(categorical_features)}")


# In[4]:


# Visualize main time series
fig, axes = plt.subplots(3, 1, figsize=(14, 10))
fig.suptitle('Wireless Network Time Series', fontsize=16, fontweight='bold')

# Move only what matplotlib needs to CPU
df_plot = df[["mac_dl_brate", "mac_ul_brate"]].to_pandas()

# Downlink bitrate
axes[0].plot(df_plot.index, df_plot['mac_dl_brate'], color='steelblue', linewidth=0.8)
axes[0].set_title('Downlink Bitrate Over Time', fontweight='bold')
axes[0].set_ylabel('Bitrate')
axes[0].grid(True, alpha=0.3)

# Uplink bitrate  
axes[1].plot(df_plot.index, df_plot['mac_ul_brate'], color='darkorange', linewidth=0.8)
axes[1].set_title('Uplink Bitrate Over Time', fontweight='bold')
axes[1].set_ylabel('Bitrate')
axes[1].grid(True, alpha=0.3)

# Both bitrates comparison
axes[2].plot(df_plot.index, df_plot['mac_dl_brate'], label='Downlink', color='steelblue', linewidth=0.8, alpha=0.7)
axes[2].plot(df_plot.index, df_plot['mac_ul_brate'], label='Uplink', color='darkorange', linewidth=0.8, alpha=0.7)
axes[2].set_title('Downlink vs Uplink Bitrate', fontweight='bold')
axes[2].set_ylabel('Bitrate')
axes[2].set_xlabel('Time')
axes[2].grid(True, alpha=0.3)
axes[2].legend()

plt.tight_layout()
plt.show()


# In[5]:


# Distribution analysis
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Bitrate Distributions', fontsize=16, fontweight='bold')

dl_brate = df['mac_dl_brate'].dropna().to_pandas()
ul_brate = df['mac_ul_brate'].dropna().to_pandas()

# Downlink distribution
axes[0].hist(dl_brate, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
axes[0].set_title('Downlink Bitrate Distribution', fontweight='bold')
axes[0].set_xlabel('Bitrate')
axes[0].set_ylabel('Frequency')
axes[0].axvline(dl_brate.mean(), color='red', linestyle='--', label=f"Mean: {dl_brate.mean():.2f}")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Uplink distribution
axes[1].hist(ul_brate, bins=50, color='darkorange', alpha=0.7, edgecolor='black')
axes[1].set_title('Uplink Bitrate Distribution', fontweight='bold')
axes[1].set_xlabel('Bitrate')
axes[1].set_ylabel('Frequency')
axes[1].axvline(ul_brate.mean(), color='red', linestyle='--', label=f"Mean: {ul_brate.mean():.2f}")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# In[6]:


# Data Cleaning
df_cleaned = copy.deepcopy(df)

# Removing unneeded columns
unneeded_cols = ['timestamp','session_id','mac_rnti','ue_ident']
df_cleaned.drop(columns=unneeded_cols, inplace=True)

# Removing constant columns
constant_cols = []
for col in df_cleaned.columns:
    if df_cleaned[col].nunique() == 1:
        constant_cols.append(col)
df_cleaned.drop(columns=constant_cols, inplace=True)

# df_cleaned["datetime"] = pd.to_datetime(df["datetime"])
df_cleaned["datetime"] = cudf.to_datetime(df["datetime"])
df_cleaned.set_index("datetime", inplace=True, drop=True)

print(df_cleaned.columns)



# In[7]:


# Feature engineering

# Ratio of successful ops to total ops
df_cleaned["mac_ul_ok_rate"] = df_cleaned['mac_ul_ok'] / (df_cleaned['mac_ul_ok'] + df_cleaned['mac_ul_nok'] + 1e-8)
df_cleaned["mac_dl_ok_rate"] = df_cleaned['mac_dl_ok'] / (df_cleaned['mac_dl_ok'] + df_cleaned['mac_dl_nok'] + 1e-8)

# Ratio of uplink ops to total ops
df_cleaned['mac_ul_rate'] = (df_cleaned['mac_ul_ok'] + df_cleaned['mac_ul_nok']) / (df_cleaned['mac_dl_ok'] + df_cleaned['mac_dl_nok'] + 1e-8)

# Ratio of uplink bitrates to total bitrates
df_cleaned["mac_brate_ul_ratio"] = df_cleaned["mac_dl_brate"] / (df_cleaned["mac_ul_brate"] + df_cleaned["mac_dl_brate"] + 1e-8)

# Ratio of uplink coding schemes to total coding schemes
df_cleaned["phy_ul_mcs_ratio"] = df_cleaned["mac_dl_mcs"] / (df_cleaned["phy_ul_mcs"] + df_cleaned["phy_dl_mcs"] + 1e-8)

# Time-based feature engineering
df_cleaned['mac_ul_brate_diff'] = df_cleaned['mac_ul_brate'].diff()
df_cleaned['mac_dl_brate_diff'] = df_cleaned['mac_dl_brate'].diff()

window = 5

df_cleaned["mac_dl_brate_mean"] = df_cleaned["mac_dl_brate"].rolling(window).mean()
df_cleaned["mac_dl_brate_std"] = df_cleaned["mac_dl_brate"].rolling(window).std()

df_cleaned["mac_ul_brate_mean"] = df_cleaned["mac_ul_brate"].rolling(window).mean()
df_cleaned["mac_ul_brate_std"] = df_cleaned["mac_ul_brate"].rolling(window).std()

# Encoding data
label_encoder = LabelEncoder()
mob_pattern_encoder = OrdinalEncoder()
df_cleaned["label"] = label_encoder.fit_transform(df_cleaned["label"]).astype("int32")
df_cleaned["mob_pattern"] = mob_pattern_encoder.fit_transform(df_cleaned[["mob_pattern"]]).astype("float32")


# In[8]:


# Correlation analysis using pandas
fig, ax = plt.subplots(figsize=(10, 8))
fig.suptitle("Feature Correlation Matrix", fontsize=16, fontweight="bold")

# Select numeric columns
numeric_cols = df_cleaned.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns
correlation_matrix = df_cleaned[numeric_cols].to_pandas().corr()

# Describe dataset
print(df_cleaned.info())

# Plot heatmap
sns.heatmap(
    correlation_matrix,
    annot=False,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    ax=ax,
    cbar_kws={"label": "Correlation"},
)
ax.set_title("Pearson Correlation between Features", fontweight="bold")

plt.tight_layout()
plt.show()

print("Strong correlations indicate features that move together")
print("This helps identify redundant features and relationships")

# Now that we are satisfied with the cleanup, we assign df the value of df_cleaned
df = df_cleaned


# In[9]:


# Helper method for graphing the distributions of key parameters according to their labels.

def plot_box_by_label(data, feature_col, enc=label_encoder, sort_labels=True):
    label_col = "label"

    labels_encoded = data[label_col].unique().to_pandas().to_numpy()

    if sort_labels:
        labels_encoded = np.sort(labels_encoded)

    labels_decoded = enc.inverse_transform(cudf.Series(labels_encoded)).to_pandas().to_numpy()

    grouped_data = [
        data[data[label_col] == lbl][feature_col].dropna().to_pandas().values
        for lbl in labels_encoded
    ]

    plt.figure(figsize=(10, 6))
    box = plt.boxplot(
        grouped_data,
        tick_labels=labels_decoded,
        showfliers=False,
        patch_artist=True
    )


    for patch in box['boxes']:
        patch.set_alpha(0.6)
        patch.set_facecolor("teal")

    plt.xlabel(label_col)
    plt.ylabel(feature_col)
    plt.title(f"{feature_col} distribution by {label_col}")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# In[10]:


features = [
    "mac_dl_ok",
    "mac_ul_ok",
    "mac_dl_ok_rate",
    "mac_ul_ok_rate",
    "mac_dl_brate",
    "mac_ul_brate",
    "mac_dl_mcs",
    "phy_ul_mcs",
    "mac_ul_rate",
    "mob_pattern",
    "phy_ul_mcs_ratio",
    "mac_brate_ul_ratio"
]

# Plot the "OK operations"
for feature in features[0:2]:
    plot_box_by_label(df, feature)


# In[11]:


# Plot the rate of "OK operations"
for feature in features[2:4]:
    plot_box_by_label(df, feature)

# I would have assumed that the ratio of OK ops would affect the labels more.


# In[12]:


# Plot the bitrates
for feature in features[4:6]:
    plot_box_by_label(df, feature)


# In[13]:


# Plot the coding schemes
for feature in features[6:8]:
    plot_box_by_label(df, feature)


# In[14]:


# Plot the rate of uplink ops
plot_box_by_label(df, features[8])

# Plot the mob pattern
plot_box_by_label(df, features[9])

# This is surprising, because I would expect the movement patterns to affect the outputs more heavily.


# In[15]:


# Identify the top 10 most correlated features with network traffic types
top10 = (
    correlation_matrix['label']
    .drop('label')
    .abs()
    .sort_values(ascending=False)
    .head(10)
)

top10


# In[16]:


# Create the X, y values

df = df[[
    "mac_dl_ok",
    "mac_ul_ok",
    "mac_dl_brate",
    "mac_ul_brate",
    "mac_dl_mcs",
    "phy_ul_mcs",
    "mac_ul_rate",
    "label",
    "phy_ul_mcs_ratio",
    "mac_brate_ul_ratio",
    "mac_ul_brate_mean",
    "mac_ul_brate_std",
    "mac_ul_brate_diff",
    "mac_dl_brate_diff"
]]


# In[17]:


# Creating data using a window

def create_windowed_data(
    data, target_col_idx, h, l, test_size=0.2, include_target_history=True
):
    # Convert input to GPU array
    if isinstance(data, cudf.DataFrame):
        data_array = data.to_cupy()
    elif hasattr(data, "values"):
        data_array = cp.asarray(data.values, dtype=cp.float32)
    else:
        data_array = cp.asarray(data, dtype=cp.float32)

    # Ensure numeric dtype
    data_array = data_array.astype(cp.float32)

    n_samples, n_features = data_array.shape
    n_windows = n_samples - h - l + 1

    if include_target_history:
        source_array = data_array
    else:
        feature_cols = [j for j in range(n_features) if j != target_col_idx]
        source_array = data_array[:, feature_cols]

    # Create all sliding windows at once
    X = cp.lib.stride_tricks.sliding_window_view(
        source_array, window_shape=h, axis=0
    )

    # Keep only valid windows
    X = X[:n_windows]

    # sliding_window_view gives shape roughly (n_windows, features, h)
    # transpose to (n_windows, h, features)
    X = cp.transpose(X, (0, 2, 1)).astype(cp.float32)

    # Targets
    y = data_array[h + l - 1:h + l - 1 + n_windows, target_col_idx].astype(cp.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )

    return X_train, X_test, y_train, y_test

x_train, x_test, y_train, y_test = create_windowed_data(
    df,
    target_col_idx=df.columns.get_loc("label"),
    h=5,
    l=1,
    include_target_history=False
)

X_train_flat = x_train.reshape(x_train.shape[0], -1).astype(cp.float32)
X_test_flat = x_test.reshape(x_test.shape[0], -1).astype(cp.float32)
y_train_flat = y_train.ravel().astype(cp.int32)
y_test_flat = y_test.ravel().astype(cp.int32)


# In[18]:


models = {}

time_taken = {}


# In[19]:


# APPROACH 1: RANDOM FOREST 

rf_model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED)

start_t = time.time()
rf_model.fit(
    X_train_flat,
    y_train_flat
)
time_elapsed = time.time() - start_t

models['Random Forest'] = rf_model
time_taken['Random Forest'] = {'Fitting': time_elapsed}


# In[20]:


# APPROACH 2: XGBoost

gr_model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="gpu_hist",
    predictor="gpu_predictor",
    random_state=RANDOM_SEED,
    eval_metric="mlogloss"
)

start_t = time.time()
gr_model.fit(
    cp.asnumpy(X_train_flat),  
    cp.asnumpy(y_train_flat)
)
time_elapsed = time.time() - start_t

models["XGBoost"] = gr_model
time_taken["XGBoost"] = {"Fitting": time_elapsed}


# In[ ]:


# APPROACH 3: LOGISTIC CLASSIFIER

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)



poly = PolynomialFeatures(
    degree=2,
    interaction_only=True,   
    include_bias=False      
)
X_train_poly = poly.fit_transform(X_train_scaled)

lg_model = LogisticRegression(
    penalty="elasticnet",
    l1_ratio=0.5,
    C=1.0,
    max_iter=2000,
    tol=1e-5
)

start_t = time.time()
lg_model.fit(X_train_poly, y_train_flat)
time_elapsed = time.time() - start_t

models["Logistic Regression"] = {
    "model": lg_model,
    "scaler": scaler,
    "poly": poly
}
time_taken["Logistic Regression"] = {"Fitting": time_elapsed}


# In[23]:


# APPROACH 4: KNN

knn_model = KNeighborsClassifier(n_neighbors=8)

start_t = time.time()
knn_model.fit(
    X_train_flat,
    y_train_flat
)
time_elapsed = time.time() - start_t

models['KNN Model'] = knn_model
time_taken['KNN Model'] = {'Fitting': time_elapsed}


# In[24]:


############ EVALUATION ############

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

fig1, ax1 = plt.subplots(2, 2, figsize=(12, 10))
ax1 = ax1.flatten()

fig2, ax2 = plt.subplots(2, 2, figsize=(14, 12))
fig2.subplots_adjust(wspace=0.5, hspace=1.0)
ax2 = ax2.flatten()

# Flatten test data once on GPU

# Move true labels to CPU once for sklearn metrics
y_test_cpu = cp.asnumpy(y_test.ravel().astype(cp.int32))

for i, (model_name, model) in enumerate(models.items()):
    start_t = time.time()

    if model_name == "Logistic Regression":
        X_test_scaled = model["scaler"].transform(X_test_flat)
        y_pred_gpu = model["model"].predict(X_test_scaled)
        y_pred_cpu = cp.asnumpy(cp.asarray(y_pred_gpu).ravel().astype(cp.int32))

    elif model_name == "XGBoost":
        y_pred_cpu = gr_model.predict(cp.asnumpy(X_test_flat)).astype(np.int32)

    else:
        y_pred_gpu = model.predict(X_test_flat)
        y_pred_cpu = cp.asnumpy(cp.asarray(y_pred_gpu).ravel().astype(cp.int32))

    time_elapsed = time.time() - start_t
    time_taken[model_name]["Predicting"] = time_elapsed

    # Metrics on CPU with sklearn
    precision = precision_score(y_test_cpu, y_pred_cpu, average="weighted", zero_division=0)
    recall = recall_score(y_test_cpu, y_pred_cpu, average="weighted", zero_division=0)
    f1 = f1_score(y_test_cpu, y_pred_cpu, average="weighted", zero_division=0)
    accuracy = accuracy_score(y_test_cpu, y_pred_cpu)

    # Plot metric bars
    ax1[i].bar(
        ["precision", "recall", "f1", "accuracy"],
        [precision, recall, f1, accuracy],
        color="teal",
        edgecolor="black"
    )
    ax1[i].set_title(model_name)
    ax1[i].set_ylim(0, 1)

    # Confusion matrix on CPU for display
    classes = np.unique(np.concatenate([y_test_cpu, y_pred_cpu]))

    # Decode class ids back to label names
    class_names = label_encoder.inverse_transform(cudf.Series(classes)).to_pandas().tolist()

    cm = confusion_matrix(
        y_test_cpu,
        y_pred_cpu,
        labels=classes,
        normalize="true"
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(
        ax=ax2[i],
        cmap="magma",
        colorbar=False,
        values_format=".1f"
    )

    ax2[i].grid(False)
    ax2[i].set_title(model_name)

for j in range(len(models), 4):
    fig1.delaxes(ax1[j])
    fig2.delaxes(ax2[j])

fig1.subplots_adjust(wspace=0.3, hspace=0.3)
fig2.subplots_adjust(wspace=0.3, hspace=0.3)

plt.show()


# In[ ]:


# Time taken to fit the models

for (model_name, times) in time_taken.items():
    print(f"===={model_name} Time Taken====")
    print(f"Time to fit the data: {times['Fitting']} seconds")
    print(f"Time to predict the data: {times['Predicting']} seconds")

# Pop the Logistic model as it's only a baseline and not intended for the ensemble
# models.pop('Logistic Regression')


# In[ ]:


# Helper to fix KNN wasting VRAM. I'm training it in batches

def knn_predict_proba_batched(model, X, batch_size=10000):
    outputs = []

    for i in range(0, X.shape[0], batch_size):
        X_batch = X[i:i+batch_size]
        probs = model.predict_proba(X_batch)
        outputs.append(cp.asarray(probs, dtype=cp.float32))

    return cp.vstack(outputs)


# In[ ]:


############ ENSEMBLE MODEL: STACKING

import gc
import time
import cupy as cp
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

gc.collect()
cp.get_default_memory_pool().free_all_blocks()
cp.get_default_pinned_memory_pool().free_all_blocks()

# Flatten once

y_train_cpu = cp.asnumpy(y_train.ravel().astype(cp.int32))
y_test_cpu = cp.asnumpy(y_test.ravel().astype(cp.int32))

X_meta_train_parts = []
X_meta_test_parts = []

start_t = time.time()

for name, model in models.items():
    if name == "KNN Model":
        continue

    print(f"Building meta-features for {name}...")

    if name == "XGBoost":
        train_proba = model.predict_proba(cp.asnumpy(X_train_flat)).astype(np.float32)
        test_proba = model.predict_proba(cp.asnumpy(X_test_flat)).astype(np.float32)

    elif name == "Logistic Regression":
        X_train_scaled = model["scaler"].transform(X_train_flat)
        X_test_scaled = model["scaler"].transform(X_test_flat)

        if "poly" in model:
            X_train_scaled = model["poly"].transform(X_train_scaled)
            X_test_scaled = model["poly"].transform(X_test_scaled)

        train_proba = cp.asnumpy(cp.asarray(model["model"].predict_proba(X_train_scaled), dtype=cp.float32))
        test_proba = cp.asnumpy(cp.asarray(model["model"].predict_proba(X_test_scaled), dtype=cp.float32))

    else:
        train_proba = cp.asnumpy(cp.asarray(model.predict_proba(X_train_flat), dtype=cp.float32))
        test_proba = cp.asnumpy(cp.asarray(model.predict_proba(X_test_flat), dtype=cp.float32))

    X_meta_train_parts.append(train_proba)
    X_meta_test_parts.append(test_proba)

    del train_proba, test_proba
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()

X_meta_train = np.hstack(X_meta_train_parts).astype(np.float32)
X_meta_test = np.hstack(X_meta_test_parts).astype(np.float32)

meta_model = SkLogisticRegression(
    max_iter=1000,
    random_state=RANDOM_SEED
)

meta_model.fit(X_meta_train, y_train_cpu)
fitting_t = time.time() - start_t

start_t = time.time()
y_pred = meta_model.predict(X_meta_test).astype(np.int32)
predicting_t = time.time() - start_t

precision = precision_score(y_test_cpu, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test_cpu, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test_cpu, y_pred, average="weighted", zero_division=0)
accuracy = accuracy_score(y_test_cpu, y_pred)

plt.figure(figsize=(8, 5))
plt.bar(
    ["precision", "recall", "f1", "accuracy"],
    [precision, recall, f1, accuracy],
    color="teal",
    edgecolor="black"
)
plt.title("Ensemble (Stacking)")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

classes = np.unique(np.concatenate([y_test_cpu, y_pred]))
class_names = label_encoder.inverse_transform(cudf.Series(classes)).to_pandas().tolist()

cm = confusion_matrix(
    y_test_cpu,
    y_pred,
    labels=classes,
    normalize="true"
)

fig, ax = plt.subplots(figsize=(12, 10))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    ax=ax,
    cmap="magma",
    colorbar=False,
    values_format=".1f"
)

ax.set_title("Ensemble (Stacking)")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.grid(False)
plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

print(
    f"Precision={precision}\n"
    f"Recall={recall}\n"
    f"F1={f1}\n"
    f"Accuracy={accuracy}\n"
    f"Time taken to fit data={fitting_t}\n"
    f"Time taken to predict data={predicting_t}"
)


# In[ ]:




