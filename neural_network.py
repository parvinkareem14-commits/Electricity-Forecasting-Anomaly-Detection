"""
Neural Network Module for Electricity Load Forecasting.
Implements Deep Neural Network regression with multi-framework support
(TensorFlow/Keras, PyTorch, or Scikit-Learn Neural Network).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Check available backends
BACKEND = "sklearn"
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping
    BACKEND = "tensorflow"
except Exception:
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
        BACKEND = "pytorch"
    except Exception:
        from sklearn.neural_network import MLPRegressor
        BACKEND = "sklearn"

print(f"[Module 8] Neural Network Engine backend: {BACKEND}")


def prepare_neural_network_data(df, target_col='Global_active_power', test_ratio=0.2):
    """
    Prepares features, scales inputs, and creates time-series sequential train/test splits.
    """
    df_feat = df.copy()
    
    # Lag and moving average features
    df_feat['lag_1'] = df_feat[target_col].shift(1)
    df_feat['lag_2'] = df_feat[target_col].shift(2)
    df_feat['lag_24'] = df_feat[target_col].shift(24)
    df_feat['rolling_mean_6'] = df_feat[target_col].shift(1).rolling(window=6).mean()
    df_feat['rolling_mean_24'] = df_feat[target_col].shift(1).rolling(window=24).mean()
    df_feat['rolling_std_24'] = df_feat[target_col].shift(1).rolling(window=24).std()
    
    df_feat = df_feat.dropna().copy()
    
    feature_cols = [
        'lag_1', 'lag_2', 'lag_24',
        'rolling_mean_6', 'rolling_mean_24', 'rolling_std_24',
        'Hour', 'Day_of_Week', 'Month', 'Is_Weekend'
    ]
    feature_cols = [c for c in feature_cols if c in df_feat.columns]
    
    X = df_feat[feature_cols].values
    y = df_feat[target_col].values
    
    split_idx = int(len(df_feat) * (1 - test_ratio))
    
    X_train_raw, X_test_raw = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    dates_test = df_feat.index[split_idx:]
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    
    return X_train, X_test, y_train, y_test, dates_test, scaler, feature_cols


def build_and_train_nn(X_train, y_train, epochs=40, batch_size=64, validation_split=0.2, random_state=42):
    """
    Builds and trains a Deep Neural Network model using TensorFlow, PyTorch, or Scikit-Learn MLP.
    """
    global BACKEND
    # Re-detect backend in case new libraries were just installed
    if 'torch' not in globals() and BACKEND != "tensorflow":
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
            from torch.utils.data import DataLoader, TensorDataset
            BACKEND = "pytorch"
        except Exception:
            pass

    val_size = int(len(X_train) * validation_split)
    train_size = len(X_train) - val_size
    
    X_tr, X_val = X_train[:train_size], X_train[train_size:]
    y_tr, y_val = y_train[:train_size], y_train[train_size:]

    if BACKEND == "tensorflow":
        print("[Module 8] Training Deep Neural Network with TensorFlow/Keras...")
        tf.random.set_seed(random_state)
        np.random.seed(random_state)
        
        model = Sequential([
            Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            BatchNormalization(),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dropout(0.1),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=0)
        
        history = model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=1
        )
        return model, history.history['loss'], history.history['val_loss'], "tensorflow"

    elif BACKEND == "pytorch":
        print("[Module 8] Training Deep Neural Network with PyTorch...")
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(random_state)
        np.random.seed(random_state)

        class PyTorchDeepNN(nn.Module):
            def __init__(self, input_dim):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(input_dim, 64),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(32, 16),
                    nn.ReLU(),
                    nn.Linear(16, 1)
                )
            def forward(self, x):
                return self.net(x)

        model = PyTorchDeepNN(X_train.shape[1])
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-5)

        train_dataset = TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(y_tr).unsqueeze(1))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        X_val_t = torch.FloatTensor(X_val)
        y_val_t = torch.FloatTensor(y_val).unsqueeze(1)

        train_losses, val_losses = [], []
        best_val_loss = float('inf')
        best_weights = None

        for epoch in range(epochs):
            model.train()
            batch_losses = []
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                out = model(batch_x)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())

            avg_train_loss = float(np.mean(batch_losses))
            model.eval()
            with torch.no_grad():
                val_out = model(X_val_t)
                v_loss = float(criterion(val_out, y_val_t).item())

            train_losses.append(avg_train_loss)
            val_losses.append(v_loss)

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_weights = model.state_dict()

            if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_train_loss:.4f} - Val Loss: {v_loss:.4f}")

        if best_weights is not None:
            model.load_state_dict(best_weights)

        return model, train_losses, val_losses, "pytorch"

    else:
        print("[Module 8] Training Neural Network using Scikit-Learn MLPRegressor...")
        from sklearn.neural_network import MLPRegressor
        model = MLPRegressor(
            hidden_layer_sizes=(64, 32, 16),
            activation='relu',
            solver='adam',
            max_iter=epochs,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=validation_split,
            verbose=False
        )
        model.fit(X_train, y_train)
        train_loss = getattr(model, 'loss_curve_', [0.5, 0.3, 0.2])
        val_loss = getattr(model, 'validation_scores_', [0.6, 0.4, 0.25])
        return model, train_loss, val_loss, "sklearn"


def evaluate_nn_model(model, X_test, y_test, framework="pytorch"):
    """
    Computes regression evaluation metrics (R2, MAE, MSE, RMSE) for the Neural Network.
    """
    if framework == "tensorflow":
        y_pred = model.predict(X_test, verbose=0).flatten()
    elif framework == "pytorch":
        import torch
        model.eval()
        with torch.no_grad():
            y_pred = model(torch.FloatTensor(X_test)).squeeze().numpy()
    else:
        y_pred = model.predict(X_test)
        
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    metrics = {
        'R2_Score': float(r2),
        'MAE': float(mae),
        'MSE': float(mse),
        'RMSE': float(rmse)
    }
    return metrics, y_pred


def plot_nn_results(train_loss, val_loss, dates_test, y_test, y_pred, save_dir=None, num_samples=300):
    """
    Generates:
    1. Training vs. Validation Loss Curve
    2. Actual vs. Predicted Neural Network Forecast
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # 1. Loss Curve
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(train_loss, label='Training Loss (MSE)', color='#1f77b4', lw=2)
    if len(val_loss) > 0 and isinstance(val_loss[0], (int, float)):
        ax1.plot(val_loss, label='Validation Loss (MSE)', color='#d62728', lw=2, linestyle='--')
    ax1.set_title('Neural Network: Training vs. Validation Loss Curve', fontsize=13, fontweight='bold', pad=12)
    ax1.set_xlabel('Epochs', fontsize=11)
    ax1.set_ylabel('Mean Squared Error (MSE)', fontsize=11)
    ax1.legend(frameon=True, fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    # 2. Actual vs Predicted Load Trend
    y_test_sub = pd.Series(y_test[:num_samples], index=dates_test[:num_samples])
    y_pred_sub = pd.Series(y_pred[:num_samples], index=dates_test[:num_samples])
    
    fig2, ax2 = plt.subplots(figsize=(14, 6))
    ax2.plot(y_test_sub.index, y_test_sub.values, label='Actual Load (kW)', color='#1f77b4', lw=2, alpha=0.85)
    ax2.plot(y_pred_sub.index, y_pred_sub.values, label='Neural Network Forecast (kW)', color='#2ca02c', lw=2, linestyle='--')
    ax2.set_title('Neural Network Electricity Load Forecasting: Actual vs Predicted', fontsize=14, fontweight='bold', pad=12)
    ax2.set_xlabel('Timestamp', fontsize=12)
    ax2.set_ylabel('Global Active Power (kW)', fontsize=12)
    ax2.legend(loc='upper right', frameon=True, fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig1.savefig(os.path.join(save_dir, 'module8_nn_loss_curve.png'), dpi=300)
        fig2.savefig(os.path.join(save_dir, 'module8_nn_forecast_trend.png'), dpi=300)
        
    return fig1, fig2
