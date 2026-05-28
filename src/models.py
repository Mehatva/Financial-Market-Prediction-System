import pandas as pd
import numpy as np
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import joblib
import os
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from src.candle_cnn import CandleCNNClassifier, build_image_dataset

logger = logging.getLogger(__name__)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, features)
        out, _ = self.lstm(x)
        out = out[:, -1, :] # Get the last sequence output
        out = self.fc(out)
        return out

class PyTorchLSTMClassifier:
    def __init__(self, input_size=None, sequence_length=10, epochs=20, lr=0.001):
        self.input_size = input_size
        self.sequence_length = sequence_length
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None

    def _init_model(self, x_shape):
        if self.model is None:
            input_dim = x_shape[2] # (batch, seq, feature)
            self.model = LSTMModel(input_dim)
            self.model.to(self.device)

    def _create_sequences(self, X, y):
        Xs, ys = [], []
        for i in range(len(X) - self.sequence_length):
            Xs.append(X[i:(i + self.sequence_length)])
            ys.append(y[i + self.sequence_length - 1]) # predict target at end of sequence
        return np.array(Xs), np.array(ys)

    def fit(self, X, y):
        # Standardize inside sequences
        X_seq, y_seq = self._create_sequences(X, y)
        if len(X_seq) == 0: return self
        
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y_seq, dtype=torch.float32).unsqueeze(1).to(self.device)
        
        self._init_model(X_tensor.shape)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        
        self.model.train()
        for epoch in range(self.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X):
        # We need fake targets to use the sequence builder
        fake_y = np.zeros(len(X))
        X_seq, _ = self._create_sequences(X, fake_y)
        if len(X_seq) == 0: return np.array([])
        
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            predictions = (torch.sigmoid(outputs) > 0.5).int().cpu().numpy().flatten()
        return predictions

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        # We need to load state dict but we must instantiate model first.
        # It's tricky because input_size is unknown until fit(), but for loading we can infer from state_dict.
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        # Infer input size from lstm.weight_ih_l0
        in_dim = state_dict['lstm.weight_ih_l0'].shape[1]
        self.model = LSTMModel(in_dim)
        self.model.to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

class MarketPredictor:
    def __init__(self, params: dict = None):
        """
        Initializes the MarketPredictor with Models.
        Accepts optional `params` dict for hyperparameter tuning. 
        Auto-loads `best_params.json` if it exists.
        """
        import os, json
        if params is None:
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            best_params_path = os.path.join(root_dir, 'best_params.json')
            if os.path.exists(best_params_path):
                try:
                    with open(best_params_path, 'r') as f:
                        params = json.load(f)
                except Exception as e:
                    logger.warning(f"Could not parse best_params.json: {e}")
                    params = {}
            else:
                params = {}
                
        self.scaler = StandardScaler()
        
        # Extended Feature Columns Map
        self.feature_cols = [
            'SMA_20', 'SMA_50', 'EMA_20', 'Volatility_20', 
            'BB_Upper', 'BB_Lower', 'ROC_10', 'Daily_Return', 'Volume',
            'ATR_14', 'RSI_14', 'MACD', 'MACD_Signal', 
            'Lag_Return_1', 'Lag_Return_2', 'Lag_Return_3', 'Sentiment_Proxy',
            'Vol_Percentile', 'Market_Regime'
        ]

        # Pattern feature columns (dynamically populated after feature engineering)
        self.pattern_cols = [
            'Pat_Doji', 'Pat_Hammer', 'Pat_ShootingStar',
            'Pat_BullishEngulfing', 'Pat_BearishEngulfing',
            'Pat_MorningStar', 'Pat_EveningStar', 'Pat_SpinningTop'
        ]

        self.models = {
            "Logistic Regression": LogisticRegression(
                C=params.get("lr_C", 1.0),
                max_iter=1000, random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=params.get("rf_n_estimators", 100),
                max_depth=params.get("rf_max_depth", 10),
                random_state=42
            ),
            "Gradient Boosting": HistGradientBoostingClassifier(
                max_iter=params.get("gbm_max_iter", 100),
                learning_rate=params.get("gbm_learning_rate", 0.1),
                max_depth=params.get("gbm_max_depth", None),
                random_state=42
            ),
            "LSTM Neural Net": PyTorchLSTMClassifier(input_size=None, sequence_length=10),
            "Candle Pattern GBM": HistGradientBoostingClassifier(
                max_iter=params.get("cgbm_max_iter", 200),
                learning_rate=params.get("cgbm_learning_rate", 0.1),
                max_depth=params.get("cgbm_max_depth", None),
                random_state=42
            ),
            "Candle CNN": CandleCNNClassifier(epochs=15, lr=0.001),
        }
        
        # Supercharges Optuna ML tuning by skipping Deep Learning network training
        if params.get("skip_dl", False):
            self.models.pop("LSTM Neural Net", None)
            self.models.pop("Candle CNN", None)
            
        # Sklearn models that support predict_proba — used by Ensemble Voter
        self.proba_model_names = [
            "Logistic Regression", "Random Forest",
            "Gradient Boosting", "Candle Pattern GBM"
        ]
        # Confidence threshold: only count predictions where P(class) >= this
        self.confidence_threshold = 0.75

    def save_models(self, dir_path: str):
        """Saves all models and the scaler to the specified directory."""
        os.makedirs(dir_path, exist_ok=True)
        joblib.dump(self.scaler, os.path.join(dir_path, 'scaler.pkl'))
        
        for name, model in self.models.items():
            safe_name = name.replace(" ", "_").lower()
            if hasattr(model, 'save'): 
                # Deep learning models
                model.save(os.path.join(dir_path, f'{safe_name}.pt'))
            else:
                # Sklearn models
                joblib.dump(model, os.path.join(dir_path, f'{safe_name}.pkl'))
        logger.info(f"Models saved successfully to {dir_path}")

    def load_models(self, dir_path: str):
        """Loads all models and the scaler from the specified directory."""
        scaler_path = os.path.join(dir_path, 'scaler.pkl')
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        else:
            raise FileNotFoundError(f"Scaler not found at {scaler_path}")
            
        for name in list(self.models.keys()):
            safe_name = name.replace(" ", "_").lower()
            if hasattr(self.models[name], 'load'):
                # Deep learning models
                pt_path = os.path.join(dir_path, f'{safe_name}.pt')
                if os.path.exists(pt_path):
                    self.models[name].load(pt_path)
                else:
                    logger.warning(f"Model file not found for {name} at {pt_path}")
            else:
                # Sklearn models
                pkl_path = os.path.join(dir_path, f'{safe_name}.pkl')
                if os.path.exists(pkl_path):
                    self.models[name] = joblib.load(pkl_path)
                else:
                    logger.warning(f"Model file not found for {name} at {pkl_path}")
        logger.info(f"Models loaded successfully from {dir_path}")

    def evaluate_models(self, df: pd.DataFrame):
        """Evaluate all models using TimeSeries CV. Returns dict with per-model metrics."""
        avail_pattern_cols = [c for c in self.pattern_cols if c in df.columns]
        logger.info(f"Pattern columns available: {avail_pattern_cols}")

        # Build image dataset once for CNN
        logger.info("Pre-building candlestick image dataset for CNN (this may take a minute)...")
        X_images, y_images, img_indices = build_image_dataset(df)
        logger.info(f"Image dataset ready: {len(X_images)} images.")

        missing_cols = [col for col in self.feature_cols + ['Target'] if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing essential columns: {missing_cols}")

        X_all = df[self.feature_cols]
        X_pat = df[avail_pattern_cols] if avail_pattern_cols else df[self.feature_cols]
        y_all = df['Target']

        tscv = TimeSeriesSplit(n_splits=5)
        results = {}

        # ── Storage for ensemble: collect per-fold proba predictions ──────────
        # fold_probas[fold_idx] = list of (y_test_arr, proba_arr) per proba model
        fold_ensemble_preds = []   # list of (y_test, majority_vote_preds) per fold
        fold_proba_data = {name: [] for name in self.proba_model_names}
        # We'll store (test_indices, predictions, probas) per fold for proba models
        proba_fold_results = {name: [] for name in self.proba_model_names}

        for name, model in self.models.items():
            if name == "Ensemble Voter":
                continue   # handled separately after individual models
            logger.info(f"Evaluating {name} using TimeSeries Cross-Validation...")
            cv_scores = []
            cv_thresh_scores = []
            cv_coverage = []

            # ── Candle CNN ────────────────────────────────────────────────────
            if name == "Candle CNN":
                for train_idx, test_idx in tscv.split(X_images):
                    X_tr, X_te = X_images[train_idx], X_images[test_idx]
                    y_tr = y_images[train_idx]
                    y_te = y_images[test_idx]
                    fold_model = CandleCNNClassifier(epochs=15, lr=0.001)
                    fold_model.fit(X_tr, y_tr)
                    preds = fold_model.predict(X_te)
                    if len(preds) > 0:
                        min_len = min(len(y_te), len(preds))
                        acc = accuracy_score(y_te[:min_len], preds[:min_len])
                        cv_scores.append(acc)
                    # CNN has no predict_proba so no thresholding
                    cv_thresh_scores.append(acc if len(preds) > 0 else 0.0)
                    cv_coverage.append(1.0)

            # ── Candle Pattern GBM ────────────────────────────────────────────
            elif name == "Candle Pattern GBM":
                for fold_i, (train_index, test_index) in enumerate(tscv.split(X_pat)):
                    X_train, X_test = X_pat.iloc[train_index], X_pat.iloc[test_index]
                    y_train, y_test = y_all.iloc[train_index], y_all.iloc[test_index]
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    probas = model.predict_proba(X_test)[:, 1]   # P(up)
                    acc = accuracy_score(y_test, preds)
                    cv_scores.append(acc)

                    # Confidence thresholding
                    max_prob = np.maximum(probas, 1 - probas)
                    mask = max_prob >= self.confidence_threshold
                    coverage = mask.mean()
                    cv_coverage.append(coverage)
                    if mask.sum() > 0:
                        thresh_acc = accuracy_score(y_test.values[mask], preds[mask])
                        cv_thresh_scores.append(thresh_acc)
                    else:
                        cv_thresh_scores.append(0.0)

                    proba_fold_results[name].append((y_test.values, preds, probas))

            # ── LSTM ──────────────────────────────────────────────────────────
            elif name == "LSTM Neural Net":
                for train_index, test_index in tscv.split(X_all):
                    X_train, X_test = X_all.iloc[train_index], X_all.iloc[test_index]
                    y_train, y_test = y_all.iloc[train_index], y_all.iloc[test_index]
                    X_train_scaled = self.scaler.fit_transform(X_train)
                    X_test_scaled = self.scaler.transform(X_test)
                    model.fit(X_train_scaled, y_train.values)
                    predictions = model.predict(X_test_scaled)
                    y_test_adjusted = y_test.values[min(len(y_test)-len(predictions), 9):]
                    min_len = min(len(y_test_adjusted), len(predictions))
                    if min_len > 0:
                        acc = accuracy_score(y_test_adjusted[:min_len], predictions[:min_len])
                        cv_scores.append(acc)
                        cv_thresh_scores.append(acc)
                        cv_coverage.append(1.0)

            # ── All other sklearn models (with predict_proba) ─────────────────
            else:
                for fold_i, (train_index, test_index) in enumerate(tscv.split(X_all)):
                    X_train, X_test = X_all.iloc[train_index], X_all.iloc[test_index]
                    y_train, y_test = y_all.iloc[train_index], y_all.iloc[test_index]
                    X_train_scaled = self.scaler.fit_transform(X_train)
                    X_test_scaled = self.scaler.transform(X_test)
                    model.fit(X_train_scaled, y_train)
                    predictions = model.predict(X_test_scaled)
                    probas = model.predict_proba(X_test_scaled)[:, 1]
                    acc = accuracy_score(y_test, predictions)
                    cv_scores.append(acc)

                    # Confidence thresholding
                    max_prob = np.maximum(probas, 1 - probas)
                    mask = max_prob >= self.confidence_threshold
                    coverage = mask.mean()
                    cv_coverage.append(coverage)
                    if mask.sum() > 0:
                        thresh_acc = accuracy_score(y_test.values[mask], predictions[mask])
                        cv_thresh_scores.append(thresh_acc)
                    else:
                        cv_thresh_scores.append(0.0)

                    if name in proba_fold_results:
                        proba_fold_results[name].append((y_test.values, predictions, probas))

            mean_acc = np.mean(cv_scores) if cv_scores else 0.0
            std_acc  = np.std(cv_scores)  if cv_scores else 0.0
            mean_thresh = np.mean(cv_thresh_scores) if cv_thresh_scores else 0.0
            mean_cov    = np.mean(cv_coverage)       if cv_coverage else 0.0

            results[name] = {
                "mean_accuracy":      mean_acc,
                "std_accuracy":       std_acc,
                "thresh_accuracy":    mean_thresh,
                "coverage":           mean_cov,
            }
            logger.info(
                f"{name} | Overall: {mean_acc*100:.2f}% | "
                f"Confident ({self.confidence_threshold*100:.0f}%+): {mean_thresh*100:.2f}% "
                f"(coverage {mean_cov*100:.1f}%)"
            )

        # ── Ensemble Voter ────────────────────────────────────────────────────
        # Majority vote across all proba models using per-fold held-out predictions.
        logger.info("Evaluating Ensemble Voter using TimeSeries Cross-Validation...")
        ensemble_cv_scores = []
        ensemble_thresh_scores = []
        ensemble_coverage = []

        n_folds = 5
        for fold_i in range(n_folds):
            # Gather predictions from each proba model for this fold
            all_preds = []
            all_probas = []
            ref_y = None
            for mname in self.proba_model_names:
                fold_data = proba_fold_results[mname]
                if fold_i >= len(fold_data):
                    continue
                y_test_arr, preds_arr, probas_arr = fold_data[fold_i]
                all_preds.append(preds_arr)
                all_probas.append(probas_arr)
                ref_y = y_test_arr

            if not all_preds or ref_y is None:
                continue

            # Majority vote
            stacked = np.stack(all_preds, axis=1)   # (N, num_models)
            majority = (stacked.mean(axis=1) >= 0.5).astype(int)
            acc = accuracy_score(ref_y, majority)
            ensemble_cv_scores.append(acc)

            # Average probability across models → confidence
            avg_proba = np.stack(all_probas, axis=1).mean(axis=1)
            max_prob = np.maximum(avg_proba, 1 - avg_proba)
            mask = max_prob >= self.confidence_threshold
            coverage = mask.mean()
            ensemble_coverage.append(coverage)
            if mask.sum() > 0:
                thresh_acc = accuracy_score(ref_y[mask], majority[mask])
                ensemble_thresh_scores.append(thresh_acc)

        mean_ens = np.mean(ensemble_cv_scores) if ensemble_cv_scores else 0.0
        std_ens  = np.std(ensemble_cv_scores)  if ensemble_cv_scores else 0.0
        mean_ens_thresh = np.mean(ensemble_thresh_scores) if ensemble_thresh_scores else 0.0
        mean_ens_cov    = np.mean(ensemble_coverage)      if ensemble_coverage else 0.0

        results["Ensemble Voter"] = {
            "mean_accuracy":   mean_ens,
            "std_accuracy":    std_ens,
            "thresh_accuracy": mean_ens_thresh,
            "coverage":        mean_ens_cov,
        }
        logger.info(
            f"Ensemble Voter | Overall: {mean_ens*100:.2f}% | "
            f"Confident ({self.confidence_threshold*100:.0f}%+): {mean_ens_thresh*100:.2f}% "
            f"(coverage {mean_ens_cov*100:.1f}%)"
        )

        return results

    def train_and_predict(self, df: pd.DataFrame) -> dict:
        """
        Fast execution path for live inference.
        1. Prepares the data (dropping NaNs).
        2. Fits the sklearn models on all available data except the very last row.
        3. Generates a prediction specifically for the very last row.
        Returns the predictions and confidences for the live UI.
        """
        data = df.copy().dropna()
        if len(data) < 10:
            raise ValueError("Insufficient data after dropna()")
            
        # Target variable doesn't matter for the last row (we are predicting it!)
        # Crucial: Reset index if it's Date/Datetime, then drop those columns
        if data.index.name in ('Date', 'Datetime'):
            data = data.reset_index()
            
        X = data.drop(columns=['Next_Day_Return', 'Target', 'Date', 'Datetime'], errors='ignore')
        X = X.select_dtypes(include=[np.number]).astype(np.float32)
        y = data['Target'] if 'Target' in data else np.zeros(len(data))
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Candles pattern features mapping for GBM
        bullish_patterns = ['Pat_Hammer', 'Pat_BullishEngulfing', 'Pat_MorningStar']
        bearish_patterns = ['Pat_ShootingStar', 'Pat_BearishEngulfing', 'Pat_EveningStar']
        neutral_patterns = ['Pat_Doji', 'Pat_SpinningTop']
        pattern_cols = [col for col in X.columns if col in bullish_patterns + bearish_patterns + neutral_patterns]
        X_pat = X[pattern_cols] if pattern_cols else X_scaled
        
        # Train on everything EXCEPT the last row
        X_train = X_scaled[:-1]
        X_train_pat = X_pat.iloc[:-1] if isinstance(X_pat, pd.DataFrame) else X_pat[:-1]
        y_train = y.iloc[:-1]
        
        # The row we want to predict
        X_live = X_scaled[-1].reshape(1, -1)
        X_live_pat = X_pat.iloc[-1].values.reshape(1, -1) if isinstance(X_pat, pd.DataFrame) else X_pat[-1].reshape(1, -1)
        
        # Determine dynamic confidence threshold based on Market Regime
        regime = X.iloc[-1]['Market_Regime'] if 'Market_Regime' in X.columns else 1
        dynamic_threshold = 0.65 if regime != 0 else 0.75
        
        live_results = {}
        ensemble_votes = []
        ensemble_probas = []
        
        for name, model in self.models.items():
            if name in ["Candle CNN", "Ensemble Voter", "LSTM Neural Net"]:
                continue # Skip deep learning for instant API response (< 1s latency)
                
            X_tr = X_train_pat if name == "Candle Pattern GBM" else X_train
            X_te = X_live_pat if name == "Candle Pattern GBM" else X_live
                
            model.fit(X_tr, y_train)
            pred = model.predict(X_te)[0]
            
            # Get confidence
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_te)[0]
                conf = np.max(proba)
                is_confident = conf >= dynamic_threshold
            else:
                conf = 0.5
                is_confident = False
                
            live_results[name] = {
                "prediction": int(pred),
                "confidence": float(conf),
                "is_confident": bool(is_confident)
            }
            
            if name in self.proba_model_names:
                ensemble_votes.append(pred)
                if hasattr(model, "predict_proba"):
                    ensemble_probas.append(proba)
                    
        # Calculate Ensemble Voter for live row
        if ensemble_votes:
            # Majority vote
            up_votes = sum(1 for v in ensemble_votes if v == 1)
            down_votes = len(ensemble_votes) - up_votes
            live_prediction = 1 if up_votes > down_votes else 0
            
            # Average probability
            avg_proba = np.mean(ensemble_probas, axis=0) if ensemble_probas else [0.5, 0.5]
            live_confidence = float(np.max(avg_proba))
            
            live_results["Ensemble Voter"] = {
                "prediction": live_prediction,
                "confidence": live_confidence,
                "is_confident": live_confidence >= dynamic_threshold,
                "vote_split": f"{up_votes} UP / {down_votes} DOWN"
            }
            
        return live_results

    def train_models(self, df: pd.DataFrame):
        """Fits all models on the entire provided DataFrame."""
        logger.info("Training models on full dataset...")
        data = df.copy().dropna()
        if len(data) < 10:
            raise ValueError("Insufficient data after dropna()")
            
        if data.index.name in ('Date', 'Datetime'):
            data = data.reset_index()
            
        X = data.drop(columns=['Next_Day_Return', 'Target', 'Date', 'Datetime'], errors='ignore')
        X = X.select_dtypes(include=[np.number]).astype(np.float32)
        y = data['Target'] if 'Target' in data else np.zeros(len(data))
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Pattern features mapping for GBM
        bullish_patterns = ['Pat_Hammer', 'Pat_BullishEngulfing', 'Pat_MorningStar']
        bearish_patterns = ['Pat_ShootingStar', 'Pat_BearishEngulfing', 'Pat_EveningStar']
        neutral_patterns = ['Pat_Doji', 'Pat_SpinningTop']
        pattern_cols = [col for col in X.columns if col in bullish_patterns + bearish_patterns + neutral_patterns]
        X_pat = X[pattern_cols] if pattern_cols else X_scaled
        
        for name, model in self.models.items():
            logger.info(f"Fitting {name}...")
            if name == "Ensemble Voter":
                continue
            elif name == "Candle CNN":
                X_img, y_img, _ = build_image_dataset(data)
                if len(X_img) > 0:
                    model.fit(X_img, y_img)
            elif name == "LSTM Neural Net":
                model.fit(X_scaled, y.values)
            elif name == "Candle Pattern GBM":
                model.fit(X_pat, y)
            else:
                model.fit(X_scaled, y)
        logger.info("Finished training all models.")

    def infer_live(self, df: pd.DataFrame, weights: dict = None) -> dict:
        """
        Runs inference only on the very last row of the provided DataFrame.
        Assumes models are already trained and loaded.
        
        Args:
            df: DataFrame containing the latest features.
            weights: Optional dict of model weights {name: weight}.
        """
        data = df.copy().dropna()
        if len(data) < 1:
            raise ValueError("Insufficient data after dropna()")
            
        if data.index.name in ('Date', 'Datetime'):
            data = data.reset_index()
            
        X = data.drop(columns=['Next_Day_Return', 'Target', 'Date', 'Datetime'], errors='ignore')
        X = X.select_dtypes(include=[np.number]).astype(np.float32)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Pattern features mapping
        bullish_patterns = ['Pat_Hammer', 'Pat_BullishEngulfing', 'Pat_MorningStar']
        bearish_patterns = ['Pat_ShootingStar', 'Pat_BearishEngulfing', 'Pat_EveningStar']
        neutral_patterns = ['Pat_Doji', 'Pat_SpinningTop']
        pattern_cols = [col for col in X.columns if col in bullish_patterns + bearish_patterns + neutral_patterns]
        X_pat = X[pattern_cols] if pattern_cols else X_scaled
        
        # The row we want to predict
        X_live = X_scaled[-1].reshape(1, -1)
        X_live_pat = X_pat.iloc[-1].values.reshape(1, -1) if isinstance(X_pat, pd.DataFrame) else X_pat[-1].reshape(1, -1)
        
        # Determine dynamic confidence threshold based on Market Regime
        regime = X.iloc[-1]['Market_Regime'] if 'Market_Regime' in X.columns else 1
        dynamic_threshold = 0.65 if regime != 0 else 0.75
        
        live_results = {}
        ensemble_votes = []
        ensemble_probas = []
        
        for name, model in self.models.items():
            if name == "Ensemble Voter":
                continue 
                
            try:
                # Need to build a single image window for CNN
                if name == "Candle CNN":
                    # We need the last 30 rows
                    if len(data) >= 30:
                        X_img, _, _ = build_image_dataset(data.tail(30))
                        if len(X_img) == 1:
                            pred = model.predict(X_img)[0]
                            conf = 0.5 # CNN doesn't have predict_proba here
                        else:
                            pred, conf = 0, 0.5
                    else:
                        pred, conf = 0, 0.5
                elif name == "LSTM Neural Net":
                    if len(X_scaled) >= 10:
                        lstm_preds = model.predict(X_scaled[-10:])
                        pred = lstm_preds[-1] if len(lstm_preds) > 0 else 0
                    else:
                        pred = 0
                    conf = 0.5
                else:
                    # [FIX] Wrap numpy array in DataFrame to maintain feature names and suppress warnings
                    X_te_raw = X_live_pat if name == "Candle Pattern GBM" else X_live
                    feature_names = pattern_cols if name == "Candle Pattern GBM" else X.columns
                    X_te = pd.DataFrame(X_te_raw, columns=feature_names)
                    
                    pred = model.predict(X_te)[0]
                    # Get confidence
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(X_te)[0]
                        conf = np.max(proba)
                    else:
                        conf = 0.5
                        
                is_confident = conf >= dynamic_threshold
                
                live_results[name] = {
                    "prediction": int(pred),
                    "confidence": float(conf),
                    "is_confident": bool(is_confident)
                }
                
                if name in self.proba_model_names:
                    ensemble_votes.append(pred)
                    if hasattr(model, "predict_proba"):
                        ensemble_probas.append(proba)
            except Exception as e:
                logger.error(f"Inference failed for {name}: {e}")
                
        # Calculate Ensemble Voter for live row (Weighted if weights provided)
        if ensemble_votes:
            if weights:
                # Weighted Majority Vote
                total_weight = 0
                weighted_sum = 0
                up_votes = 0
                down_votes = 0
                for i, name in enumerate(self.proba_model_names):
                    if i < len(ensemble_votes):
                        w = weights.get(name, 1.0)
                        v = ensemble_votes[i]
                        weighted_sum += v * w
                        total_weight += w
                        if v == 1: up_votes += 1
                        else: down_votes += 1
                
                live_prediction = 1 if (weighted_sum / total_weight) >= 0.5 else 0
                
                # Weighted Confidence
                weighted_conf_sum = 0
                for i, name in enumerate(self.proba_model_names):
                    if i < len(ensemble_probas):
                        w = weights.get(name, 1.0)
                        weighted_conf_sum += np.max(ensemble_probas[i]) * w
                live_confidence = float(weighted_conf_sum / total_weight)
            else:
                # Simple Majority vote (Legacy)
                up_votes = sum(1 for v in ensemble_votes if v == 1)
                down_votes = len(ensemble_votes) - up_votes
                live_prediction = 1 if up_votes > down_votes else 0
                
                # Average probability
                avg_proba = np.mean(ensemble_probas, axis=0) if ensemble_probas else [0.5, 0.5]
                live_confidence = float(np.max(avg_proba))
            
            live_results["Ensemble Voter"] = {
                "prediction": live_prediction,
                "confidence": live_confidence,
                "is_confident": live_confidence >= dynamic_threshold,
                "vote_split": f"{up_votes} UP / {down_votes} DOWN" if not weights else "Weighted Decision"
            }
            
            # [NEW] Attach the raw feature row for the trader to use (e.g. ATR for stops)
            if not X.empty:
                live_results["meta"] = X.iloc[-1].to_dict()
                
        return live_results
