import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# 1. Basic config
SEED = 42
DATA_PATH = "D:/phd/Dr Wang/data_generated.csv"
BATCH_SIZE = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 2. Load data
df = pd.read_csv(DATA_PATH)

print("Data shape:", df.shape)
print("Columns:")
print(df.columns.tolist())

# 3. Construct outcome y
hamd_cols = [f"HAMD{i:02d}" for i in range(1, 18)]

df["y"] = df[hamd_cols].sum(axis=1)

print("\nOutcome y summary:")
print(df["y"].describe())

# 4. Define treatment and features
patient_col = "UNIQUEID"
treatment_col = "THERAPY"

# Numeric covariates
numeric_cols = [
    "VISIT",
    "AGE",
    "THERCODE",
    "THERCOD1",
    "THERCOD2",
    "THERPHAS",
]

# Categorical covariates
categorical_cols = [
    "PROTOCOL",
    "THERAPY_STATUS",
    "THERAPY1",
    "THERAPY2",
    "ORIGIN",
    "GENDER",
    "GEOCODE",
]

# Do not use these as x
exclude_cols = (
    ["RAW_ID", patient_col, treatment_col, "y"]
    + hamd_cols
)

print("\nNumeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)
print("Treatment column:", treatment_col)

# 5. Patient-level split
unique_patients = df[patient_col].unique()

train_ids, temp_ids = train_test_split(
    unique_patients,
    test_size=0.30,
    random_state=SEED,
)

val_ids, test_ids = train_test_split(
    temp_ids,
    test_size=0.50,
    random_state=SEED,
)

train_df = df[df[patient_col].isin(train_ids)].copy()
val_df = df[df[patient_col].isin(val_ids)].copy()
test_df = df[df[patient_col].isin(test_ids)].copy()

print("\nSplit sizes:")
print("Train rows:", len(train_df), "Train patients:", train_df[patient_col].nunique())
print("Val rows:", len(val_df), "Val patients:", val_df[patient_col].nunique())
print("Test rows:", len(test_df), "Test patients:", test_df[patient_col].nunique())

# Check leakage
train_patient_set = set(train_df[patient_col])
val_patient_set = set(val_df[patient_col])
test_patient_set = set(test_df[patient_col])

assert len(train_patient_set & val_patient_set) == 0
assert len(train_patient_set & test_patient_set) == 0
assert len(val_patient_set & test_patient_set) == 0

print("Patient-level leakage check passed.")

# 6. Numeric preprocessing
num_mean = train_df[numeric_cols].mean()
num_std = train_df[numeric_cols].std()

# Avoid division by zero
num_std = num_std.replace(0, 1.0)


def transform_numeric(dataframe):
    x_num = (dataframe[numeric_cols] - num_mean) / num_std
    x_num = x_num.fillna(0.0)
    return x_num.astype(np.float32).values

# 7. Categorical preprocessing

cat_maps = {}

for col in categorical_cols:
    values = train_df[col].astype(str).fillna("UNK").unique().tolist()
    values = sorted(values)

    # 0 is reserved for unknown category
    mapping = {value: idx + 1 for idx, value in enumerate(values)}
    mapping["UNK"] = 0

    cat_maps[col] = mapping


def transform_categorical(dataframe):
    cat_arrays = []

    for col in categorical_cols:
        mapping = cat_maps[col]

        encoded = (
            dataframe[col]
            .astype(str)
            .fillna("UNK")
            .map(lambda x: mapping.get(x, 0))
            .astype(np.int64)
            .values
        )

        cat_arrays.append(encoded)

    x_cat = np.stack(cat_arrays, axis=1)
    return x_cat


cat_cardinalities = []

for col in categorical_cols:
    # +1 because index 0 is UNK
    cardinality = max(cat_maps[col].values()) + 1
    cat_cardinalities.append(cardinality)

print("\nCategorical cardinalities:")
for col, card in zip(categorical_cols, cat_cardinalities):
    print(col, card)

# 8. Treatment mapping
treatment_values = sorted(train_df[treatment_col].astype(str).unique().tolist())
treatment_to_idx = {value: idx for idx, value in enumerate(treatment_values)}
idx_to_treatment = {idx: value for value, idx in treatment_to_idx.items()}

num_treatments = len(treatment_to_idx)

print("\nTreatment mapping:")
print(treatment_to_idx)
print("Number of treatments:", num_treatments)


def transform_treatment(dataframe):
    treatment = (
        dataframe[treatment_col]
        .astype(str)
        .map(lambda x: treatment_to_idx[x])
        .astype(np.int64)
        .values
    )
    return treatment

# 9. Dataset
class DepressionDataset(Dataset):
    def __init__(self, dataframe):
        self.x_num = transform_numeric(dataframe)
        self.x_cat = transform_categorical(dataframe)
        self.treatment = transform_treatment(dataframe)
        self.y = dataframe["y"].astype(np.float32).values

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            "x_num": torch.tensor(self.x_num[idx], dtype=torch.float32),
            "x_cat": torch.tensor(self.x_cat[idx], dtype=torch.long),
            "treatment": torch.tensor(self.treatment[idx], dtype=torch.long),
            "y": torch.tensor(self.y[idx], dtype=torch.float32),
        }


train_dataset = DepressionDataset(train_df)
val_dataset = DepressionDataset(val_df)
test_dataset = DepressionDataset(test_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# 10. Test one batch
batch = next(iter(train_loader))

print("\nOne batch check:")
print("x_num shape:", batch["x_num"].shape)
print("x_cat shape:", batch["x_cat"].shape)
print("treatment shape:", batch["treatment"].shape)
print("y shape:", batch["y"].shape)
print("First y values:", batch["y"][:5])



import torch.nn as nn
import torch.nn.functional as F


# 11. Baseline Model
class BaselineModel(nn.Module):
    def __init__(
        self,
        num_numeric_features,
        cat_cardinalities,
        num_treatments,
        cat_emb_dim=8,
        treatment_emb_dim=16,
        s_dim=64,
        c_dim=64,
        dropout=0.1,
    ):
        super().__init__()

        self.num_treatments = num_treatments
        self.s_dim = s_dim
        self.c_dim = c_dim

        # Categorical embeddings
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(cardinality, cat_emb_dim)
            for cardinality in cat_cardinalities
        ])

        input_dim = num_numeric_features + len(cat_cardinalities) * cat_emb_dim

        # Encoder: x -> [S, C]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, s_dim + c_dim),
        )

        # Propensity head: C -> treatment logits
        self.propensity_head = nn.Sequential(
            nn.Linear(c_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_treatments),
        )

        # Treatment embedding for outcome model
        self.treatment_embedding = nn.Embedding(num_treatments, treatment_emb_dim)

        # Outcome model: S + C + treatment embedding -> y
        outcome_input_dim = s_dim + c_dim + treatment_emb_dim

        self.outcome_model = nn.Sequential(
            nn.Linear(outcome_input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 1),
        )

        # ITE head: S + C -> K treatment effects
        self.ite_head = nn.Sequential(
            nn.Linear(s_dim + c_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_treatments),
        )

    def encode_input(self, x_num, x_cat):
        cat_embs = []

        for j, emb_layer in enumerate(self.cat_embeddings):
            emb = emb_layer(x_cat[:, j])
            cat_embs.append(emb)

        x_cat_emb = torch.cat(cat_embs, dim=1)
        x = torch.cat([x_num, x_cat_emb], dim=1)

        return x

    def encode(self, x_num, x_cat):
        x = self.encode_input(x_num, x_cat)
        z = self.encoder(x)

        S = z[:, :self.s_dim]
        C = z[:, self.s_dim:]

        return S, C

    def predict_outcome(self, S, C, treatment):
        t_emb = self.treatment_embedding(treatment)
        outcome_input = torch.cat([S, C, t_emb], dim=1)
        y_hat = self.outcome_model(outcome_input).squeeze(1)
        return y_hat

    def forward(self, x_num, x_cat, treatment):
        S, C = self.encode(x_num, x_cat)

        treatment_logits = self.propensity_head(C)
        y_hat = self.predict_outcome(S, C, treatment)
        ite_pred = self.ite_head(torch.cat([S, C], dim=1))

        return {
            "S": S,
            "C": C,
            "treatment_logits": treatment_logits,
            "y_hat": y_hat,
            "ite_pred": ite_pred,
        }

# 12. Test model forward pass
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\nUsing device:", device)

model = BaselineModel(
    num_numeric_features=len(numeric_cols),
    cat_cardinalities=cat_cardinalities,
    num_treatments=num_treatments,
).to(device)

batch = next(iter(train_loader))

x_num = batch["x_num"].to(device)
x_cat = batch["x_cat"].to(device)
treatment = batch["treatment"].to(device)
y = batch["y"].to(device)

outputs = model(x_num, x_cat, treatment)

print("\nModel forward check:")
print("S shape:", outputs["S"].shape)
print("C shape:", outputs["C"].shape)
print("treatment_logits shape:", outputs["treatment_logits"].shape)
print("y_hat shape:", outputs["y_hat"].shape)
print("ite_pred shape:", outputs["ite_pred"].shape)



# 13. Training utilities
import math
from copy import deepcopy

def compute_rbf_kernel(x, y, gamma=None):
    x_norm = (x ** 2).sum(dim=1).view(-1, 1)
    y_norm = (y ** 2).sum(dim=1).view(1, -1)

    dist = x_norm + y_norm - 2.0 * torch.matmul(x, y.t())
    dist = torch.clamp(dist, min=0.0)

    if gamma is None:
        gamma = 1.0 / x.size(1)

    kernel = torch.exp(-gamma * dist)
    return kernel


def mmd_loss_between_groups(x, y):
    if x.size(0) < 2 or y.size(0) < 2:
        return torch.tensor(0.0, device=x.device)

    k_xx = compute_rbf_kernel(x, x).mean()
    k_yy = compute_rbf_kernel(y, y).mean()
    k_xy = compute_rbf_kernel(x, y).mean()

    return k_xx + k_yy - 2.0 * k_xy

def balance_loss_mmd(C, treatment, num_treatments):
    loss = torch.tensor(0.0, device=C.device)
    pair_count = 0

    for a in range(num_treatments):
        C_a = C[treatment == a]

        for b in range(a + 1, num_treatments):
            C_b = C[treatment == b]

            if C_a.size(0) >= 2 and C_b.size(0) >= 2:
                loss = loss + mmd_loss_between_groups(C_a, C_b)
                pair_count += 1

    if pair_count == 0:
        return torch.tensor(0.0, device=C.device)

    return loss / pair_count



def variance_loss(z, eps=1e-4):
    std = torch.sqrt(z.var(dim=0) + eps)
    loss = torch.mean(F.relu(1.0 - std))
    return loss


def decorrelation_loss(z):
    z = z - z.mean(dim=0, keepdim=True)
    z = z / (z.std(dim=0, keepdim=True) + 1e-6)

    batch_size = z.size(0)
    corr = torch.matmul(z.T, z) / batch_size

    dim = corr.size(0)
    identity = torch.eye(dim, device=z.device)

    off_diag = corr - identity
    loss = (off_diag ** 2).sum() / dim

    return loss


def anti_collapse_loss(S, C):
    loss_s = variance_loss(S) + decorrelation_loss(S)
    loss_c = variance_loss(C) + decorrelation_loss(C)

    return loss_s + loss_c

#view augmentation function
def make_noisy_view(x_num, noise_std=0.01, feature_dropout=0.05):
    noise = torch.randn_like(x_num) * noise_std
    x_noisy = x_num + noise

    dropout_mask = torch.rand_like(x_num) > feature_dropout
    x_noisy = x_noisy * dropout_mask.float()

    return x_noisy

def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    num_treatments,
    lambda_prop=0.1,
    lambda_stable=0.1,
    lambda_balance=0.01,
    lambda_reg=0.001,
):
    model.train()

    total_loss = 0.0
    total_y_loss = 0.0
    total_prop_loss = 0.0
    total_stable_loss = 0.0
    total_balance_loss = 0.0
    total_reg_loss = 0.0
    total_samples = 0

    mse_loss = nn.MSELoss()
    ce_loss = nn.CrossEntropyLoss()

    for batch in loader:
        x_num = batch["x_num"].to(device)
        x_cat = batch["x_cat"].to(device)
        treatment = batch["treatment"].to(device)
        y = batch["y"].to(device)

        outputs = model(x_num, x_cat, treatment)

        y_hat = outputs["y_hat"]
        treatment_logits = outputs["treatment_logits"]
        S = outputs["S"]
        C = outputs["C"]

        loss_y = mse_loss(y_hat, y)
        loss_prop = ce_loss(treatment_logits, treatment)

        # Stable representation loss
        x_num_view1 = make_noisy_view(x_num)
        x_num_view2 = make_noisy_view(x_num)

        S1, _ = model.encode(x_num_view1, x_cat)
        S2, _ = model.encode(x_num_view2, x_cat)

        loss_stable = mse_loss(S1, S2)
        loss_balance = balance_loss_mmd(C, treatment, num_treatments)
        loss_reg = anti_collapse_loss(S, C)

        loss = (
            loss_y
            + lambda_prop * loss_prop
            + lambda_stable * loss_stable
            + lambda_balance * loss_balance
            + lambda_reg * loss_reg
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_y_loss += loss_y.item() * batch_size
        total_prop_loss += loss_prop.item() * batch_size
        total_stable_loss += loss_stable.item() * batch_size
        total_balance_loss += loss_balance.item() * batch_size
        total_reg_loss += loss_reg.item() * batch_size
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "y_loss": total_y_loss / total_samples,
        "prop_loss": total_prop_loss / total_samples,
        "stable_loss": total_stable_loss / total_samples,
        "balance_loss": total_balance_loss / total_samples,
        "reg_loss": total_reg_loss / total_samples,
    }


def evaluate(model, loader, device):
    model.eval()

    total_sq_error = 0.0
    total_abs_error = 0.0
    total_samples = 0

    correct_treatment = 0
    total_treatment = 0

    with torch.no_grad():
        for batch in loader:
            x_num = batch["x_num"].to(device)
            x_cat = batch["x_cat"].to(device)
            treatment = batch["treatment"].to(device)
            y = batch["y"].to(device)

            outputs = model(x_num, x_cat, treatment)

            y_hat = outputs["y_hat"]
            treatment_logits = outputs["treatment_logits"]

            sq_error = (y_hat - y) ** 2
            abs_error = torch.abs(y_hat - y)

            total_sq_error += sq_error.sum().item()
            total_abs_error += abs_error.sum().item()
            total_samples += y.size(0)

            pred_treatment = treatment_logits.argmax(dim=1)
            correct_treatment += (pred_treatment == treatment).sum().item()
            total_treatment += treatment.size(0)

    rmse = math.sqrt(total_sq_error / total_samples)
    mae = total_abs_error / total_samples
    propensity_acc = correct_treatment / total_treatment

    return {
        "rmse": rmse,
        "mae": mae,
        "propensity_acc": propensity_acc,
    }


# 14. Train baseline factual model
model = BaselineModel(
    num_numeric_features=len(numeric_cols),
    cat_cardinalities=cat_cardinalities,
    num_treatments=num_treatments,
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-5,
)

max_epochs = 100
patience = 15
lambda_prop = 0.1
lambda_stable = 0.1
lambda_balance = 0.01
lambda_reg = 0.001

best_val_rmse = float("inf")
best_state = None
epochs_without_improvement = 0

for epoch in range(1, max_epochs + 1):
    train_metrics = train_one_epoch(
        model=model,
        loader=train_loader,
        optimizer=optimizer,
        device=device,
        num_treatments=num_treatments,
        lambda_prop=lambda_prop,
        lambda_stable=lambda_stable,
        lambda_balance=lambda_balance,
        lambda_reg=lambda_reg,
    )

    val_metrics = evaluate(
        model=model,
        loader=val_loader,
        device=device,
    )

    print(
        f"Epoch {epoch:03d} | "
        f"Train Loss: {train_metrics['loss']:.4f} | "
        f"Train Y Loss: {train_metrics['y_loss']:.4f} | "
        f"Train Prop Loss: {train_metrics['prop_loss']:.4f} | "
        f"Train Stable Loss: {train_metrics['stable_loss']:.4f} | "
        f"Train Balance Loss: {train_metrics['balance_loss']:.4f} | "
        f"Train Reg Loss: {train_metrics['reg_loss']:.4f} | "
        f"Val RMSE: {val_metrics['rmse']:.4f} | "
        f"Val MAE: {val_metrics['mae']:.4f} | "
        f"Val Prop Acc: {val_metrics['propensity_acc']:.4f}"
    )

    if val_metrics["rmse"] < best_val_rmse:
        best_val_rmse = val_metrics["rmse"]
        best_state = deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print(f"Early stopping at epoch {epoch}")
        break

model.load_state_dict(best_state)

test_metrics = evaluate(
    model=model,
    loader=test_loader,
    device=device,
)

print("\nBest validation RMSE:", best_val_rmse)
print("Test RMSE:", test_metrics["rmse"])
print("Test MAE:", test_metrics["mae"])
print("Test propensity accuracy:", test_metrics["propensity_acc"])


# 15. Compute baseline treatment
baseline_treatment_name = train_df[treatment_col].value_counts().idxmax()
baseline_treatment_idx = treatment_to_idx[baseline_treatment_name]

print("\nBaseline treatment:", baseline_treatment_name)
print("Baseline treatment index:", baseline_treatment_idx)

def compute_pseudo_ite_labels(
    model,
    loader,
    device,
    num_treatments,
    baseline_treatment_idx,
    propensity_clip=0.05,
    winsorize_quantile=0.01,
):
    model.eval()

    all_x_num = []
    all_x_cat = []
    all_treatment = []
    all_y = []
    all_pseudo_ite = []

    with torch.no_grad():
        for batch in loader:
            x_num = batch["x_num"].to(device)
            x_cat = batch["x_cat"].to(device)
            treatment = batch["treatment"].to(device)
            y = batch["y"].to(device)

            outputs = model(x_num, x_cat, treatment)

            S = outputs["S"]
            C = outputs["C"]
            treatment_logits = outputs["treatment_logits"]

            propensity = torch.softmax(treatment_logits, dim=1)
            propensity = torch.clamp(
                propensity,
                min=propensity_clip,
                max=1.0 - propensity_clip,
            )

            batch_size = y.size(0)

            # m_hat_all stores predicted outcome under each treatment
            m_hat_all = []

            for t in range(num_treatments):
                t_tensor = torch.full(
                    size=(batch_size,),
                    fill_value=t,
                    dtype=torch.long,
                    device=device,
                )

                y_hat_t = model.predict_outcome(S, C, t_tensor)
                m_hat_all.append(y_hat_t)

            m_hat_all = torch.stack(m_hat_all, dim=1)

            # DR_i(t) = m_i(t) + I(T_i=t)/e_i(t) * (y_i - m_i(t))
            dr_outcomes = m_hat_all.clone()

            for t in range(num_treatments):
                indicator = (treatment == t).float()
                correction = indicator / propensity[:, t] * (y - m_hat_all[:, t])
                dr_outcomes[:, t] = m_hat_all[:, t] + correction

            # pseudo ITE relative to baseline treatment
            baseline_dr = dr_outcomes[:, baseline_treatment_idx].unsqueeze(1)
            pseudo_ite = dr_outcomes - baseline_dr

            all_x_num.append(x_num.cpu())
            all_x_cat.append(x_cat.cpu())
            all_treatment.append(treatment.cpu())
            all_y.append(y.cpu())
            all_pseudo_ite.append(pseudo_ite.cpu())

    all_x_num = torch.cat(all_x_num, dim=0)
    all_x_cat = torch.cat(all_x_cat, dim=0)
    all_treatment = torch.cat(all_treatment, dim=0)
    all_y = torch.cat(all_y, dim=0)
    all_pseudo_ite = torch.cat(all_pseudo_ite, dim=0)

    # Winsorization: clip extreme pseudo ITE values
    lower = torch.quantile(all_pseudo_ite, winsorize_quantile, dim=0)
    upper = torch.quantile(all_pseudo_ite, 1.0 - winsorize_quantile, dim=0)

    all_pseudo_ite = torch.maximum(all_pseudo_ite, lower)
    all_pseudo_ite = torch.minimum(all_pseudo_ite, upper)

    return all_x_num, all_x_cat, all_treatment, all_y, all_pseudo_ite

class ITEDataset(Dataset):
    def __init__(self, x_num, x_cat, treatment, y, pseudo_ite):
        self.x_num = x_num
        self.x_cat = x_cat
        self.treatment = treatment
        self.y = y
        self.pseudo_ite = pseudo_ite

    def __len__(self):
        return self.y.size(0)

    def __getitem__(self, idx):
        return {
            "x_num": self.x_num[idx],
            "x_cat": self.x_cat[idx],
            "treatment": self.treatment[idx],
            "y": self.y[idx],
            "pseudo_ite": self.pseudo_ite[idx],
        }
    
train_x_num_ite, train_x_cat_ite, train_treatment_ite, train_y_ite, train_pseudo_ite = (
    compute_pseudo_ite_labels(
        model=model,
        loader=train_loader,
        device=device,
        num_treatments=num_treatments,
        baseline_treatment_idx=baseline_treatment_idx,
        propensity_clip=0.05,
        winsorize_quantile=0.01,
    )
)

print("\nPseudo ITE label shape:", train_pseudo_ite.shape)
print("Pseudo ITE label mean:", train_pseudo_ite.mean(dim=0))
print("Pseudo ITE label std:", train_pseudo_ite.std(dim=0))
print("Pseudo ITE min:", train_pseudo_ite.min())
print("Pseudo ITE max:", train_pseudo_ite.max())
print("Pseudo ITE overall mean:", train_pseudo_ite.mean())
print("Pseudo ITE overall std:", train_pseudo_ite.std())



pseudo_ite_mean = train_pseudo_ite.mean(dim=0, keepdim=True)
pseudo_ite_std = train_pseudo_ite.std(dim=0, keepdim=True) + 1e-6

train_pseudo_ite_scaled = (train_pseudo_ite - pseudo_ite_mean) / pseudo_ite_std

print("\nUsing standardized pseudo ITE labels for optimized model")
print("Scaled pseudo ITE mean:", train_pseudo_ite_scaled.mean(dim=0))
print("Scaled pseudo ITE std:", train_pseudo_ite_scaled.std(dim=0))


ite_train_dataset = ITEDataset(
    x_num=train_x_num_ite,
    x_cat=train_x_cat_ite,
    treatment=train_treatment_ite,
    y=train_y_ite,
    pseudo_ite=train_pseudo_ite_scaled,
)

ite_train_loader = DataLoader(
    ite_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

def train_ite_head_one_epoch(model, loader, optimizer, device):
    # Keep frozen modules in eval mode
    model.eval()

    # Only train ITE head
    model.ite_head.train()

    total_loss = 0.0
    total_samples = 0

    mse_loss = nn.MSELoss()

    for batch in loader:
        x_num = batch["x_num"].to(device)
        x_cat = batch["x_cat"].to(device)
        pseudo_ite = batch["pseudo_ite"].to(device)

        with torch.no_grad():
            S, C = model.encode(x_num, x_cat)

        ite_pred = model.ite_head(torch.cat([S, C], dim=1))

        loss_ite = mse_loss(ite_pred, pseudo_ite)

        optimizer.zero_grad()
        loss_ite.backward()
        optimizer.step()

        batch_size = x_num.size(0)
        total_loss += loss_ite.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples

# 16. Train ITE head

for param in model.encoder.parameters():
    param.requires_grad = False

for param in model.cat_embeddings.parameters():
    param.requires_grad = False

for param in model.propensity_head.parameters():
    param.requires_grad = False

for param in model.treatment_embedding.parameters():
    param.requires_grad = False

for param in model.outcome_model.parameters():
    param.requires_grad = False

for param in model.ite_head.parameters():
    param.requires_grad = True

ite_optimizer = torch.optim.Adam(
    model.ite_head.parameters(),
    lr=3e-3,
    weight_decay=1e-5,
)

ite_epochs = 50

for epoch in range(1, ite_epochs + 1):
    ite_loss = train_ite_head_one_epoch(
        model=model,
        loader=ite_train_loader,
        optimizer=ite_optimizer,
        device=device,
    )

    print(f"ITE Epoch {epoch:03d} | Train ITE Loss: {ite_loss:.4f}")


# 17. Diffusion denoiser
class DiffusionDenoiser(nn.Module):
    def __init__(
        self,
        s_dim,
        c_dim,
        num_treatments,
        treatment_emb_dim=16,
        step_emb_dim=32,
        hidden_dim=128,
        num_steps=100,
    ):
        super().__init__()

        self.num_steps = num_steps

        self.treatment_embedding = nn.Embedding(num_treatments, treatment_emb_dim)
        self.step_embedding = nn.Embedding(num_steps, step_emb_dim)

        input_dim = c_dim + s_dim + treatment_emb_dim + step_emb_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, c_dim),
        )

    def forward(self, noisy_C, S, treatment, step):
        t_emb = self.treatment_embedding(treatment)
        step_emb = self.step_embedding(step)

        x = torch.cat([noisy_C, S, t_emb, step_emb], dim=1)
        pred_noise = self.net(x)

        return pred_noise
    
# 18. Diffusion schedule
NUM_DIFFUSION_STEPS = 100

beta_start = 1e-4
beta_end = 0.02

betas = torch.linspace(beta_start, beta_end, NUM_DIFFUSION_STEPS).to(device)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

# 19. Train diffusion denoiser
def train_diffusion_one_epoch(
    encoder_model,
    diffusion_model,
    loader,
    optimizer,
    device,
    alpha_bars,
    num_diffusion_steps,
):
    encoder_model.eval()
    diffusion_model.train()

    total_loss = 0.0
    total_samples = 0

    mse_loss = nn.MSELoss()

    for batch in loader:
        x_num = batch["x_num"].to(device)
        x_cat = batch["x_cat"].to(device)
        treatment = batch["treatment"].to(device)

        batch_size = x_num.size(0)

        with torch.no_grad():
            S, C = encoder_model.encode(x_num, x_cat)

        step = torch.randint(
            low=0,
            high=num_diffusion_steps,
            size=(batch_size,),
            device=device,
            dtype=torch.long,
        )

        noise = torch.randn_like(C)

        alpha_bar_t = alpha_bars[step].view(-1, 1)

        noisy_C = (
            torch.sqrt(alpha_bar_t) * C
            + torch.sqrt(1.0 - alpha_bar_t) * noise
        )

        pred_noise = diffusion_model(
            noisy_C=noisy_C,
            S=S,
            treatment=treatment,
            step=step,
        )

        loss_diff = mse_loss(pred_noise, noise)

        optimizer.zero_grad()
        loss_diff.backward()
        optimizer.step()

        total_loss += loss_diff.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples

# Freeze representation-outcome model
for param in model.parameters():
    param.requires_grad = False

model.eval()

# Create diffusion model
diffusion_model = DiffusionDenoiser(
    s_dim=64,
    c_dim=64,
    num_treatments=num_treatments,
    treatment_emb_dim=16,
    step_emb_dim=32,
    hidden_dim=128,
    num_steps=NUM_DIFFUSION_STEPS,
).to(device)

diffusion_optimizer = torch.optim.Adam(
    diffusion_model.parameters(),
    lr=1e-3,
    weight_decay=1e-5,
)


# Train diffusion
diffusion_epochs = 100
diffusion_patience = 15

best_diffusion_loss = float("inf")
best_diffusion_state = None
diffusion_epochs_without_improvement = 0

for epoch in range(1, diffusion_epochs + 1):
    diffusion_loss = train_diffusion_one_epoch(
        encoder_model=model,
        diffusion_model=diffusion_model,
        loader=train_loader,
        optimizer=diffusion_optimizer,
        device=device,
        alpha_bars=alpha_bars,
        num_diffusion_steps=NUM_DIFFUSION_STEPS,
    )

    print(
        f"Diffusion Epoch {epoch:03d} | "
        f"Train Diffusion Loss: {diffusion_loss:.4f}"
    )

    if diffusion_loss < best_diffusion_loss:
        best_diffusion_loss = diffusion_loss
        best_diffusion_state = deepcopy(diffusion_model.state_dict())
        diffusion_epochs_without_improvement = 0
    else:
        diffusion_epochs_without_improvement += 1

    if diffusion_epochs_without_improvement >= diffusion_patience:
        print(f"Diffusion early stopping at epoch {epoch}")
        break

diffusion_model.load_state_dict(best_diffusion_state)

print("\nBest diffusion loss:", best_diffusion_loss)


# 20. Reverse diffusion sampling
@torch.no_grad()
def sample_counterfactual_C(
    diffusion_model,
    S,
    treatment_cf,
    alpha_bars,
    betas,
    num_diffusion_steps,
):
    diffusion_model.eval()

    batch_size = S.size(0)
    c_dim = 64

    # Start from random noise
    C_t = torch.randn(batch_size, c_dim, device=S.device)

    for step_idx in reversed(range(num_diffusion_steps)):
        step = torch.full(
            size=(batch_size,),
            fill_value=step_idx,
            dtype=torch.long,
            device=S.device,
        )

        pred_noise = diffusion_model(
            noisy_C=C_t,
            S=S,
            treatment=treatment_cf,
            step=step,
        )

        alpha_bar_t = alpha_bars[step_idx]
        beta_t = betas[step_idx]
        alpha_t = 1.0 - beta_t

        # DDPM-style reverse update, simplified
        C_t = (1.0 / torch.sqrt(alpha_t)) * (
            C_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * pred_noise
        )

        if step_idx > 0:
            noise = torch.randn_like(C_t)
            C_t = C_t + torch.sqrt(beta_t) * noise

    return C_t

# 21. Counterfactual evaluation
@torch.no_grad()
def evaluate_counterfactual_predictions(
    model,
    diffusion_model,
    loader,
    device,
    num_treatments,
    alpha_bars,
    betas,
    num_diffusion_steps,
):
    model.eval()
    diffusion_model.eval()

    factual_preds = []
    treatment_only_cf_preds = []
    diffusion_cf_preds = []

    for batch in loader:
        x_num = batch["x_num"].to(device)
        x_cat = batch["x_cat"].to(device)
        treatment = batch["treatment"].to(device)

        S, C = model.encode(x_num, x_cat)

        # 1. factual prediction
        y_factual = model.predict_outcome(S, C, treatment)

        batch_size = x_num.size(0)

        # Save factual prediction
        factual_preds.append(y_factual.cpu())

        # For each possible treatment, compute counterfactual predictions
        treatment_only_all = []
        diffusion_all = []

        for t in range(num_treatments):
            treatment_cf = torch.full(
                size=(batch_size,),
                fill_value=t,
                dtype=torch.long,
                device=device,
            )

            # 2. treatment-only counterfactual: keep C fixed
            y_treatment_only = model.predict_outcome(S, C, treatment_cf)

            # 3. diffusion-generated counterfactual: generate C_cf
            C_cf = sample_counterfactual_C(
                diffusion_model=diffusion_model,
                S=S,
                treatment_cf=treatment_cf,
                alpha_bars=alpha_bars,
                betas=betas,
                num_diffusion_steps=num_diffusion_steps,
            )

            y_diffusion_cf = model.predict_outcome(S, C_cf, treatment_cf)

            treatment_only_all.append(y_treatment_only.cpu())
            diffusion_all.append(y_diffusion_cf.cpu())

        treatment_only_all = torch.stack(treatment_only_all, dim=1)
        diffusion_all = torch.stack(diffusion_all, dim=1)

        treatment_only_cf_preds.append(treatment_only_all)
        diffusion_cf_preds.append(diffusion_all)

    factual_preds = torch.cat(factual_preds, dim=0)
    treatment_only_cf_preds = torch.cat(treatment_only_cf_preds, dim=0)
    diffusion_cf_preds = torch.cat(diffusion_cf_preds, dim=0)

    return factual_preds, treatment_only_cf_preds, diffusion_cf_preds

# 22. Run counterfactual inference
factual_preds, treatment_only_cf_preds, diffusion_cf_preds = (
    evaluate_counterfactual_predictions(
        model=model,
        diffusion_model=diffusion_model,
        loader=test_loader,
        device=device,
        num_treatments=num_treatments,
        alpha_bars=alpha_bars,
        betas=betas,
        num_diffusion_steps=NUM_DIFFUSION_STEPS,
    )
)

print("\nCounterfactual inference results:")
print("Factual prediction shape:", factual_preds.shape)
print("Treatment-only counterfactual shape:", treatment_only_cf_preds.shape)
print("Diffusion counterfactual shape:", diffusion_cf_preds.shape)

print("\nFactual prediction mean:", factual_preds.mean().item())
print("Treatment-only CF mean by treatment:", treatment_only_cf_preds.mean(dim=0))
print("Diffusion CF mean by treatment:", diffusion_cf_preds.mean(dim=0))