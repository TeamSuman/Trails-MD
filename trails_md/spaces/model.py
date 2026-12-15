import logging
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from .scalers import TrajectoryScaler

# Space modes whose training objective is built from time-lagged pairs.
_LAGGED_MODES = ("tvae", "tica", "deep-tica", "vampnet", "spib")


def _split(features: np.ndarray, segment_lengths: Sequence[int]) -> list[np.ndarray]:
    """Split a pooled ``(n_frames, n_features)`` array into per-walker segments.

    ``segment_lengths`` are the real frame counts of the concatenated walker
    trajectories, in order. They are not constant: GROMACS writes the t=0 frame
    (``step//stride + 1`` frames), failed walkers are dropped, and memory pruning
    removes whole iterations. Raises ``ValueError`` unless they tile ``features``
    exactly, since a mismatch means pairs would straddle two trajectories.
    """
    lengths = [int(n) for n in segment_lengths]
    if any(n < 0 for n in lengths):
        raise ValueError(f"segment_lengths must be non-negative; got {lengths}")
    if sum(lengths) != len(features):
        raise ValueError(
            f"segment_lengths sum to {sum(lengths)} frames but features has "
            f"{len(features)} rows; time-lagged pairs would cross segments."
        )
    bounds = np.cumsum([0, *lengths])
    return [features[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def _lagged_pairs(
    features: np.ndarray, segment_lengths: Sequence[int], lag: int
) -> np.ndarray:
    """All ``(x_t, x_{t+lag})`` pairs formed strictly within each segment.

    Returns an array of shape ``(n_pairs, 2, n_features)``. A segment of ``n``
    frames contributes ``max(0, n - lag)`` pairs.
    """
    lag = int(lag)
    if lag < 1:
        raise ValueError(f"lag must be >= 1; got {lag}")
    features = np.asarray(features)
    if features.ndim == 1:
        features = features.reshape(-1, 1)
    pairs = [
        np.stack([seg[:-lag], seg[lag:]], axis=1)
        for seg in _split(features, segment_lengths)
        if len(seg) > lag
    ]
    if not pairs:
        return np.empty((0, 2, features.shape[1]), dtype=features.dtype)
    return np.concatenate(pairs)


def _lagged_segments(segments: list[np.ndarray], lagtime: int) -> list[np.ndarray]:
    """Drop segments too short for one lagged pair, warning once if any are."""
    kept = [seg for seg in segments if len(seg) > lagtime]
    n_dropped = len(segments) - len(kept)
    if not kept:
        raise ValueError(
            f"No segment is longer than lagtime={lagtime} frames "
            f"(lengths {[len(s) for s in segments]}); cannot form time-lagged pairs."
        )
    if n_dropped:
        logging.warning(
            "Dropped %d of %d segment(s) shorter than lagtime + 1 = %d frames "
            "from the time-lagged fit.",
            n_dropped,
            len(segments),
            lagtime + 1,
        )
    return kept


def _default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ModuleNotFoundError:
        return "cpu"


class AdaptiveSpaceModel:
    """Manages the training and projection of the ML dimensionality reduction space."""

    _DEFAULTS = {
        "lagtime": 5,
        "latent_dim": 2,
        "epochs": 50,
        "batch_size": "auto",
        "learning_rate": 5e-4,
        "encoder_hidden_dims": [256, 128],
        "decoder_hidden_dims": [128, 256],
        "dropout_rate": 0.1,
        "deep_tica_hidden_dims": [256, 128],
        # 1.0 is deeptime's default and is what every Trails-MD result published
        # before this parameter existed was produced with. Keeping it here means a
        # checkpoint written before ``tvae_beta`` was introduced restores to the
        # behaviour it actually had, rather than to a new default.
        "tvae_beta": 1.0,
        "spib_n_states": 10,
        "spib_beta": 1e-3,
        "spib_refine_rounds": 5,
        "seed": 0,
    }

    def __init__(
        self,
        space_mode: str = "tvae",
        lagtime: int = 5,
        latent_dim: int = 2,
        epochs: int = 50,
        batch_size: int | str = "auto",
        learning_rate: float = 5e-4,
        encoder_hidden_dims: list[int] | None = None,
        decoder_hidden_dims: list[int] | None = None,
        dropout_rate: float = 0.1,
        deep_tica_hidden_dims: list[int] | None = None,
        tvae_beta: float = 1.0,
        spib_n_states: int = 10,
        spib_beta: float = 1e-3,
        spib_refine_rounds: int = 5,
        seed: int = 0,
        **_: Any,
    ):
        self.type = space_mode
        self.seed = int(seed)
        self.lagtime = int(lagtime)
        self.latent_dim = int(latent_dim)
        self.epochs = int(epochs)
        self.batch_size = batch_size
        self.learning_rate = float(learning_rate)
        self.encoder_hidden_dims = list(encoder_hidden_dims or [256, 128])
        self.decoder_hidden_dims = list(decoder_hidden_dims or [128, 256])
        self.dropout_rate = float(dropout_rate)
        self.deep_tica_hidden_dims = list(deep_tica_hidden_dims or [256, 128])
        self.tvae_beta = float(tvae_beta)
        if self.tvae_beta <= 0:
            raise ValueError(f"tvae_beta must be greater than 0; got {tvae_beta}")
        self.spib_n_states = int(spib_n_states)
        self.spib_beta = float(spib_beta)
        self.spib_refine_rounds = int(spib_refine_rounds)
        self.scaler = TrajectoryScaler("minmax")
        self.model = None
        self.fitted = None  # PyTorch model used for projection
        self.device = _default_device()

    def __setstate__(self, state: dict) -> None:
        state = dict(state)
        # Backwards compatibility: pre-2.x checkpoints stored the projection
        # network under the misspelled attribute ``fited``.
        if "fited" in state and "fitted" not in state:
            state["fitted"] = state.pop("fited")
        self.__dict__.update(state)
        self.ensure_config_defaults()

    def ensure_config_defaults(self, **overrides: Any) -> None:
        defaults = dict(self._DEFAULTS)
        defaults.update(
            {key: value for key, value in overrides.items() if key in defaults}
        )
        if not hasattr(self, "type"):
            self.type = overrides.get("space_mode", "tvae")
        for key, value in defaults.items():
            if not hasattr(self, key):
                setattr(self, key, list(value) if isinstance(value, list) else value)
        if not hasattr(self, "device"):
            self.device = _default_device()

    def _batch_size(self, n_frames: int) -> int:
        """``"auto"`` means one full batch of every frame in the fit."""
        self.ensure_config_defaults()
        if self.batch_size == "auto":
            return int(n_frames)
        return int(self.batch_size)

    @staticmethod
    def _torch_features(array: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(array, dtype=np.float32)

    def fit(
        self,
        features: np.ndarray,
        segment_lengths: Sequence[int] | int | None = None,
        n_walkers: int | None = None,
        *,
        walker_length: int | None = None,
    ):
        """Fit the ML model on new trajectory features.

        features: shape (total_frames, n_features), ordered by walker then time.
        segment_lengths: real frame count of each concatenated walker segment;
            must sum to ``len(features)``. Time-lagged pairs are formed within
            segments only; segments shorter than ``lagtime + 1`` frames are
            dropped from lagged fits with one warning.

        ``walker_length=`` / ``n_walkers=`` (or the old positional
        ``fit(features, walker_length, n_walkers)``) are deprecated: they are
        mapped to ``segment_lengths=[walker_length] * n_walkers``.
        """
        if walker_length is not None or n_walkers is not None or isinstance(
            segment_lengths, (int, np.integer)
        ):
            if isinstance(segment_lengths, (int, np.integer)):
                if walker_length is not None:
                    raise TypeError("fit() got walker_length twice")
                walker_length = int(segment_lengths)
                segment_lengths = None
            if segment_lengths is not None:
                raise TypeError(
                    "fit(): pass either segment_lengths or the deprecated "
                    "walker_length/n_walkers, not both"
                )
            if walker_length is None or n_walkers is None:
                raise TypeError(
                    "fit(): the deprecated form needs both walker_length and n_walkers"
                )
            warnings.warn(
                "fit(features, walker_length, n_walkers) is deprecated; pass "
                "segment_lengths=[walker_length] * n_walkers",
                DeprecationWarning,
                stacklevel=2,
            )
            segment_lengths = [int(walker_length)] * int(n_walkers)
        elif segment_lengths is None:
            raise TypeError("fit() missing required argument: 'segment_lengths'")
        self.ensure_config_defaults()
        input_size = features.shape[-1]
        segment_lengths = [int(n) for n in segment_lengths]
        _split(features, segment_lengths)  # validate before any training work
        n_frames = len(features)

        # Reseed the torch RNG from the configured seed before every fit so that a
        # CV retrained at iteration N is reproducible regardless of the RNG draws
        # made in between (network init, DataLoader shuffling, etc.).
        try:
            import torch

            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
        except ModuleNotFoundError:
            pass

        # Fail fast with an actionable message if an optional backend is missing.
        from .registry import ensure_available, is_adaptive_space

        if is_adaptive_space(self.type):
            ensure_available(self.type)

        # Scale the features
        self.scaler.fit(features)
        scaled_features = self.scaler.transform(features)
        if self.type in ("tvae", "deep-tica", "vampnet", "spib"):
            scaled_features = self._torch_features(scaled_features)

        # Lagged objectives need continuous per-walker trajectories: split by the
        # recorded segment lengths so no pair straddles two walkers.
        traj_list: list[np.ndarray] = []
        if self.type in _LAGGED_MODES:
            traj_list = _lagged_segments(
                _split(scaled_features, segment_lengths), self.lagtime
            )

        if self.type == "tvae":
            import torch
            from deeptime.decomposition.deep import TVAE
            from deeptime.util.data import TrajectoryDataset
            from torch.utils.data import DataLoader

            from .tvae import TVAEBottleneckDecoder, TVAEBottleneckEncoder

            encoder = TVAEBottleneckEncoder(
                input_size,
                self.latent_dim,
                hidden_dims=self.encoder_hidden_dims,
                dropout_rate=self.dropout_rate,
            ).to(self.device)
            decoder = TVAEBottleneckDecoder(
                self.latent_dim,
                input_size,
                hidden_dims=self.decoder_hidden_dims,
                dropout_rate=self.dropout_rate,
            ).to(self.device)
            # beta weights the KL term: loss = mse + beta * kld / n_features.
            self.model = TVAE(
                encoder,
                decoder,
                learning_rate=self.learning_rate,
                beta=self.tvae_beta,
            )

            # Prepare data
            dataset = TrajectoryDataset.from_trajectories(self.lagtime, traj_list)

            # Simple dataloader without validation split for brevity
            loader_train = DataLoader(
                dataset,
                batch_size=self._batch_size(n_frames),
                shuffle=False,
            )

            self.model.fit(loader_train, n_epochs=self.epochs)

            fitted = self.model.fetch_model().copy()
            self.fitted = fitted.encoder.eval().to('cpu')

        elif self.type == "tica":
            from deeptime.decomposition import TICA
            self.model = TICA(dim=self.latent_dim, lagtime=self.lagtime)
            self.model.fit(traj_list)

        elif self.type == "pca":
            from sklearn.decomposition import PCA
            self.model = PCA(n_components=self.latent_dim)
            self.model.fit(scaled_features)

        elif self.type == "deep-tica":
            import torch

            import lightning as pl
            from mlcolvar.cvs import DeepTICA
            from mlcolvar.data import DictDataset, DictModule
            from mlcolvar.utils.timelagged import create_timelagged_dataset

            data_dict = {}
            for traj in traj_list:
                X = torch.tensor(traj, dtype=torch.float32)
                t = torch.arange(len(traj)).float()
                ds = create_timelagged_dataset(X, t=t, lag_time=self.lagtime)

                for k in ds.keys:
                    if k not in data_dict:
                        data_dict[k] = []
                    data_dict[k].append(ds[k])

            dataset = DictDataset({k: torch.cat(v) for k, v in data_dict.items()})
            datamodule = DictModule(
                dataset, batch_size=self._batch_size(n_frames)
            )

            self.model = DeepTICA(
                layers=[input_size, *self.deep_tica_hidden_dims, self.latent_dim]
            )

            logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

            trainer = pl.Trainer(
                max_epochs=self.epochs,
                enable_checkpointing=False,
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                trainer.fit(self.model, datamodule)

        elif self.type == "vampnet":
            import torch
            from deeptime.decomposition.deep import VAMPNet
            from deeptime.util.data import TrajectoryDataset
            from deeptime.util.torch import MLP
            from torch.utils.data import DataLoader

            lobe = MLP(
                units=[input_size, *self.encoder_hidden_dims, self.latent_dim],
                nonlinearity=torch.nn.SiLU,
            ).to(self.device)
            vampnet = VAMPNet(
                lobe=lobe, learning_rate=self.learning_rate, device=self.device
            )
            dataset = TrajectoryDataset.from_trajectories(self.lagtime, traj_list)
            loader_train = DataLoader(
                dataset,
                batch_size=self._batch_size(n_frames),
                shuffle=True,
            )
            self.model = vampnet.fit(loader_train, n_epochs=self.epochs).fetch_model()
            self.fitted = lobe.eval().to("cpu")

        elif self.type == "spib":
            from .spib import train_spib

            self.fitted, self.spib_info = train_spib(
                traj_list,
                lagtime=self.lagtime,
                latent_dim=self.latent_dim,
                hidden_dims=self.encoder_hidden_dims,
                epochs=self.epochs,
                learning_rate=self.learning_rate,
                batch_size=self._batch_size(n_frames),
                n_states=self.spib_n_states,
                beta=self.spib_beta,
                dropout=self.dropout_rate,
                device=self.device,
                seed=self.seed,
                refine_rounds=self.spib_refine_rounds,
            )
            logging.info(
                "SPIB: %d refinement round(s), label churn %s, states %d -> %d",
                self.spib_info["refine_rounds_run"],
                [f"{c:.3f}" for c in self.spib_info["label_changes"]],
                self.spib_info["n_states_initial"],
                self.spib_info["n_states_final"],
            )

        elif self.type == "deep-lda":
            # Deep-LDA is supervised: it requires per-frame state labels, so it
            # is intended for the targeted/labelled workflow (e.g. known
            # reactant/product basins) rather than fully autonomous exploration.
            raise NotImplementedError(
                "space_mode 'deep-lda' is supervised and needs per-frame state "
                "labels; it is registered for the labelled/targeted workflow but "
                "not wired into autonomous exploration. Use 'deep-tica', "
                "'vampnet', 'spib' or 'tvae' for unsupervised adaptive sampling."
            )

        else:
            raise ValueError(
                f"space_mode {self.type!r} has no training implementation."
            )

    def project(self, features: np.ndarray) -> np.ndarray:
        """Project scaled features into latent space."""
        self.ensure_config_defaults()
        scaled = self.scaler.transform(features)

        if self.type in ("tvae", "vampnet", "spib", "deep-tica"):
            import torch

        if self.type == "tvae":
            device = next(self.fitted.parameters()).device
            tensor = torch.as_tensor(
                self._torch_features(scaled), dtype=torch.float32, device=device
            )
            with torch.no_grad():
                projected = self.fitted(tensor)[0].detach().cpu().numpy()
        elif self.type == "vampnet":
            device = next(self.fitted.parameters()).device
            tensor = torch.as_tensor(
                self._torch_features(scaled), dtype=torch.float32, device=device
            )
            with torch.no_grad():
                projected = self.fitted(tensor).detach().cpu().numpy()
        elif self.type == "spib":
            device = next(self.fitted.parameters()).device
            tensor = torch.as_tensor(
                self._torch_features(scaled), dtype=torch.float32, device=device
            )
            with torch.no_grad():
                mean, _ = self.fitted(tensor)
                projected = mean.detach().cpu().numpy()
        elif self.type == "deep-tica":
            try:
                device = next(self.model.parameters()).device
            except (StopIteration, AttributeError):
                device = torch.device("cpu")
            tensor = torch.as_tensor(
                self._torch_features(scaled), dtype=torch.float32, device=device
            )
            # eval() so dropout / BatchNorm use inference behaviour; torch.no_grad
            # only disables autograd, not train-mode stochasticity. Matches the
            # tvae/vampnet/spib branches, which already call .eval().
            if hasattr(self.model, "eval"):
                self.model.eval()
            with torch.no_grad():
                projected = self.model(tensor).detach().cpu().numpy()
        elif self.type == "pca":
            projected = self.model.transform(scaled)
        elif self.type == "tica":
            # TICA transform takes a list of trajs
            projected = self.model.transform([scaled])[0]
        else:
            projected = scaled  # fallback

        return projected
