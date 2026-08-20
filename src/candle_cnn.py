import numpy as np
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend for image generation
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from io import BytesIO
from PIL import Image

logger = logging.getLogger(__name__)

IMAGE_SIZE = 64      # 64x64 pixel images
SEQUENCE_LEN = 30   # 30-day candle window per image


# ─────────────────────────────────────────────
#  Image Rendering
# ─────────────────────────────────────────────

def render_candle_image(ohlcv_window: np.ndarray, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """
    Renders a 30-day OHLCV window into a grayscale image (numpy array).

    Args:
        ohlcv_window: shape (SEQUENCE_LEN, 5) — columns: Open, High, Low, Close, Volume
        image_size: output pixel dimensions (square)

    Returns:
        np.ndarray of shape (1, image_size, image_size), dtype float32, values in [0, 1]
    """
    o, h, l, c, v = ohlcv_window[:, 0], ohlcv_window[:, 1], ohlcv_window[:, 2], ohlcv_window[:, 3], ohlcv_window[:, 4]

    # Normalize price to [0, 1] range using the window min/max
    price_min = l.min()
    price_max = h.max()
    price_range = price_max - price_min if price_max != price_min else 1.0

    def norm_price(x):
        return (x - price_min) / price_range

    dpi = 10
    fig_size = image_size / dpi
    fig, ax = plt.subplots(figsize=(fig_size, fig_size), dpi=dpi)
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    ax.set_xlim(-0.5, len(o) - 0.5)
    ax.set_ylim(-0.05, 1.05)
    ax.axis('off')

    for i in range(len(o)):
        open_n  = norm_price(o[i])
        high_n  = norm_price(h[i])
        low_n   = norm_price(l[i])
        close_n = norm_price(c[i])

        color = 'white' if close_n >= open_n else 'gray'

        # Draw wick
        ax.plot([i, i], [low_n, high_n], color=color, linewidth=0.5)

        # Draw body
        body_bottom = min(open_n, close_n)
        body_height = abs(close_n - open_n) if abs(close_n - open_n) > 0.005 else 0.005
        rect = mpatches.FancyBboxPatch(
            (i - 0.3, body_bottom), 0.6, body_height,
            boxstyle="square,pad=0", linewidth=0, color=color
        )
        ax.add_patch(rect)

    plt.tight_layout(pad=0)
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', pad_inches=0,
                facecolor='black')
    plt.close(fig)

    buf.seek(0)
    img = Image.open(buf).convert('L')   # Grayscale
    img = img.resize((image_size, image_size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr[np.newaxis, :, :]    # (1, H, W)


def build_image_dataset(df, sequence_len: int = SEQUENCE_LEN, image_size: int = IMAGE_SIZE):
    """
    Converts the full OHLCV dataframe into (images, labels) arrays
    using sliding windows of `sequence_len` days.

    Returns:
        X: np.ndarray shape (N, 1, image_size, image_size)
        y: np.ndarray shape (N,)
        indices: list of integer row indices (end of each window) for alignment
    """
    logger.info(f"Building image dataset from {len(df)} rows with sequence length {sequence_len}...")

    required = ['Open', 'High', 'Low', 'Close', 'Volume', 'Target']
    ohlcv = df[['Open', 'High', 'Low', 'Close', 'Volume']].values
    targets = df['Target'].values

    images, labels, indices = [], [], []
    total = len(df) - sequence_len
    log_every = max(1, total // 10)

    for i in range(total):
        window = ohlcv[i : i + sequence_len]
        label  = targets[i + sequence_len - 1]
        img    = render_candle_image(window, image_size)
        images.append(img)
        labels.append(label)
        indices.append(i + sequence_len - 1)
        if (i + 1) % log_every == 0:
            logger.info(f"  Rendered {i + 1}/{total} images...")

    logger.info(f"Image dataset built: {len(images)} samples.")
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int64), indices


# ─────────────────────────────────────────────
#  CNN Architecture
# ─────────────────────────────────────────────

class CandleCNN(nn.Module):
    """
    3-layer CNN for classifying candlestick chart images.
    Input: (batch, 1, 64, 64) grayscale images
    Output: (batch, 1) sigmoid probability of price going up
    """
    def __init__(self, image_size: int = IMAGE_SIZE):
        super().__init__()
        self.features = nn.Sequential(
            # Layer 1: 1 -> 16 channels
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 64 -> 32

            # Layer 2: 16 -> 32 channels
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 32 -> 16

            # Layer 3: 32 -> 64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 16 -> 8
        )
        flat_dim = 64 * (image_size // 8) * (image_size // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ─────────────────────────────────────────────
#  Sklearn-compatible Wrapper
# ─────────────────────────────────────────────

class CandleCNNClassifier:
    """
    Sklearn-compatible wrapper around CandleCNN.
    Handles image rendering, training, and prediction internally.
    Uses pre-built image arrays for efficiency during cross-validation.
    """
    def __init__(self, image_size: int = IMAGE_SIZE, epochs: int = 15, lr: float = 0.001):
        self.image_size = image_size
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None

    def _init_model(self):
        self.model = CandleCNN(self.image_size).to(self.device)

    def fit(self, X_images: np.ndarray, y: np.ndarray):
        """
        Args:
            X_images: shape (N, 1, H, W), float32 in [0,1]
            y: shape (N,), int labels
        """
        self._init_model()
        X_t = torch.tensor(X_images, dtype=torch.float32).to(self.device)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(self.device)

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)

        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for bx, by in loader:
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            scheduler.step()
            if (epoch + 1) % 5 == 0:
                logger.info(f"    CNN Epoch [{epoch+1}/{self.epochs}] Loss: {epoch_loss/len(loader):.4f}")
        return self

    def predict(self, X_images: np.ndarray) -> np.ndarray:
        """
        Args:
            X_images: shape (N, 1, H, W)
        Returns:
            predictions: shape (N,) with values 0 or 1
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_t = torch.tensor(X_images, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            out = self.model(X_t)
            preds = (out > 0.5).int().cpu().numpy().flatten()
        return preds

    def predict_proba(self, X_images: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_t = torch.tensor(X_images, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            out = self.model(X_t)
            probs = out.cpu().numpy().flatten()
        return np.vstack((1 - probs, probs)).T

    def save(self, path: str):
        if self.model is None:
            raise RuntimeError("Model not fitted. Cannot save.")
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self._init_model()
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self.model.eval()
