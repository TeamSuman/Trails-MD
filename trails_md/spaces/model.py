import contextlib
import logging
import random
import sys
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


def lagged_pairs(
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


def _lagged_segments(
    segments: list[np.ndarray], lagtime: int, warn: bool = True
) -> list[np.ndarray]:
    """Drop segments too short for one lagged pair.

    One line if any are dropped: a WARNING when ``warn``, else DEBUG (the model
    warns once, at its first fit that drops segments; every refit of a run sees
    the same short segments again, item 3.6).
    """
    kept = [seg for seg in segments if len(seg) > lagtime]
    n_dropped = len(segments) - len(kept)
    if not kept:
        raise ValueError(
            f"No segment is longer than lagtime={lagtime} frames "
            f"(lengths {[len(s) for s in segments]}); cannot form time-lagged pairs."
        )
    if n_dropped:
        logging.log(
            logging.WARNING if warn else logging.DEBUG,
            "Dropped %d of %d segment(s) shorter than lagtime + 1 = %d frames "
            "from the time-lagged fit%s.",
            n_dropped,
            len(segments),
            lagtime + 1,
            " (warned once per run; later fits log this at DEBUG)" if warn else "",
        )
    return kept


# Deep fits (tvae, vampnet, the MaxEnt state network) fetch each batch of
# time-lagged pairs with one index_select instead of one numpy row per sample
# that DataLoader's default collate converts and stacks -- about half of a TVAE /
# MaxEnt refit at 48k x 5,671 (1.2.0 Task 10 profile). The sampler, its RNG
# draws and the batch values and layout are unchanged: the fit is bit-identical
# (tests/test_refit_cost.py). False restores the per-sample loader.
BATCHED_PAIR_LOADER = True


class _BatchedPairs:
    """Map-style dataset over the pairs of a deeptime time-lagged dataset, in its
    order, with batched fetching (``__getitems__``). Holds one copy of the pairs."""

    def __init__(self, dataset: Any):
        import torch

        x, y = dataset[0 : len(dataset)]  # deeptime: all pairs, concatenated in order
        self._dataset = dataset
        self.x = torch.from_numpy(np.ascontiguousarray(x))
        self.y = torch.from_numpy(np.ascontiguousarray(y))

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index):
        return self._dataset[index]

    def __getitems__(self, indices):
        import torch

        idx = torch.as_tensor(indices, dtype=torch.long)
        # What default_collate makes of [(x_i, y_i), ...]: a list of two stacked,
        # contiguous tensors.
        return [self.x.index_select(0, idx), self.y.index_select(0, idx)]


def _as_is(batch):
    return batch


def _pair_loader(dataset: Any, batch_size: int, shuffle: bool):
    """``DataLoader(dataset, batch_size, shuffle)``, fetching a batch at a time."""
    from torch.utils.data import DataLoader

    if not BATCHED_PAIR_LOADER:
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return DataLoader(
        _BatchedPairs(dataset), batch_size=batch_size, shuffle=shuffle, collate_fn=_as_is
    )


def _heldout_split(segment_lengths: Sequence[int]) -> int | None:
    """Number of oldest segments in the ~80 % training part of a held-out check.

    Segments are in time order (iteration, then walker) and are never shuffled
    or cut: the split is the segment boundary closest to 80 % of the frames, with
    at least one segment on each side (the first such boundary on a tie). None
    with fewer than 2 segments.
    """
    lengths = [int(n) for n in segment_lengths]
    if len(lengths) < 2:
        return None
    bounds = np.cumsum(lengths)[:-1]
    return int(np.argmin(np.abs(bounds - 0.8 * sum(lengths)))) + 1


@contextlib.contextmanager
def _preserved_rng():
    """Run a diagnostic without consuming any global RNG stream.

    Saves and restores Python's ``random``, NumPy's global generator and, when
    torch is already imported, its CPU (and initialised CUDA) generators.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch = sys.modules.get("torch")
    torch_state = cuda_state = None
    if torch is not None:
        torch_state = torch.get_rng_state()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            cuda_state = torch.cuda.get_rng_state_all()
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        if torch_state is not None:
            torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _c0_epsilon(cov_00: np.ndarray, var_cutoff: float, min_rank: int) -> float:
    """C0 eigenvalue cutoff keeping the leading directions that carry ``var_cutoff``
    of the total variance (at least ``min_rank`` of them, never below deeptime's
    default 1e-6). deeptime keeps eigenvalues whose norm is >= the cutoff."""
    ev = np.sort(np.abs(np.linalg.eigvalsh(0.5 * (cov_00 + cov_00.T))))[::-1]
    total = float(ev.sum())
    if total <= 0:
        return 1e-6
    k = int(np.searchsorted(np.cumsum(ev) / total, var_cutoff) + 1)
    k = min(max(k, int(min_rank)), len(ev))
    if k >= len(ev):
        return 1e-6
    upper, lower = float(ev[k - 1]), float(ev[k])
    cut = np.sqrt(upper * lower) if lower > 0 else 0.5 * upper
    return max(1e-6, float(cut))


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
        # 1.2.0 (defaults reproduce 1.1): label-churn tolerance of the refinement,
        # and whether its stop rule skips the training after convergence.
        "spib_refine_tol": 0.01,
        "spib_refine_fix": False,
        # 1.2.0: threads of SPIB's initial k-means; 1 is the 1.1 single-threaded path.
        "spib_kmeans_threads": 1,
        # Softmax state network for spawn_scheme: entropy (vampnet only). Off by
        # default, so a checkpoint written before it existed restores without one.
        "vampnet_n_states": 8,
        "vampnet_state_head": False,
        # Refits continue from the previous network weights (same architecture and
        # input size) instead of a fresh network. Off by default, so a checkpoint
        # written before it existed refits exactly as it always did.
        "warm_start": False,
        # TICA only (1.2.0, both off by default): delay the first TICA fit until
        # there are this many frames per feature (an interim PCA map until then),
        # and keep only the C0 directions holding this fraction of the variance.
        "tica_min_frames_per_feature": None,
        "tica_var_cutoff": None,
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
        spib_refine_tol: float = 0.01,
        spib_refine_fix: bool = False,
        spib_kmeans_threads: int = 1,
        vampnet_n_states: int = 8,
        vampnet_state_head: bool = False,
        warm_start: bool = False,
        tica_min_frames_per_feature: float | None = None,
        tica_var_cutoff: float | None = None,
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
        self.spib_refine_tol = float(spib_refine_tol)
        self.spib_refine_fix = bool(spib_refine_fix)
        self.spib_kmeans_threads = int(spib_kmeans_threads)
        self.vampnet_n_states = int(vampnet_n_states)
        self.vampnet_state_head = bool(vampnet_state_head)
        self.warm_start = bool(warm_start)
        self.tica_min_frames_per_feature = (
            None if tica_min_frames_per_feature is None else float(tica_min_frames_per_feature)
        )
        self.tica_var_cutoff = None if tica_var_cutoff is None else float(tica_var_cutoff)
        # space_mode tica with tica_min_frames_per_feature: True while the map is
        # the interim PCA fitted before the first TICA fit.
        self.interim_pca = False
        self.scaler = TrajectoryScaler("minmax")
        self.model = None
        self.fitted = None  # PyTorch model used for projection
        # space_mode random: (n_features, latent_dim) Gaussian matrix, drawn once.
        self.random_matrix = None
        # space_mode vampnet + vampnet_state_head: softmax network over
        # vampnet_n_states metastable states (MaxEnt VAMPNet seeding).
        self.state_net = None
        # Facts of the last fit() that only the training loop knows (loss_final).
        self.last_fit_info: dict[str, Any] = {}
        # (input_key, input width) of the last fit: what project() may be given.
        self.fitted_input_key: tuple | None = None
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
        for key in ("random_matrix", "state_net"):
            if not hasattr(self, key):
                setattr(self, key, None)
        if not hasattr(self, "last_fit_info"):
            self.last_fit_info = {}
        if not hasattr(self, "interim_pca"):
            self.interim_pca = False
        if not hasattr(self, "short_segments_warned"):
            # Set at the first fit that drops short segments (warned once, 3.6).
            self.short_segments_warned = False
        if not hasattr(self, "fitted_input_key"):
            # Pickled before 1.2.0: the inputs were not recorded; not checkable.
            self.fitted_input_key = None

    @staticmethod
    def _first_in_features(net) -> int | None:
        """Input width of the first Linear layer of ``net`` (None if none)."""
        if net is None:
            return None
        try:
            import torch

            for layer in net.modules():
                if isinstance(layer, torch.nn.Linear):
                    return int(layer.in_features)
        except ModuleNotFoundError:
            return None
        return None

    # Fields of the 1.1 signature (type .. deep_tica_hidden_dims); 1.2.0 appended
    # vampnet_n_states and dropout_rate.
    _ARCH_SIGNATURE_1_1_FIELDS = 7

    def _arch_signature(self, input_size: int, input_key: Any = None) -> tuple:
        # ``input_key`` names WHICH features feed the network (feature type and
        # selected columns); equal width alone does not mean equal inputs.
        # vampnet_n_states is the MaxEnt state network's output width and the
        # dropout rate is built into the tvae/spib layers: a change of either
        # cannot continue the old network.
        return (
            self.type,
            int(input_size),
            input_key,
            self.latent_dim,
            tuple(self.encoder_hidden_dims),
            tuple(self.decoder_hidden_dims),
            tuple(self.deep_tica_hidden_dims),
            int(self.vampnet_n_states),
            float(self.dropout_rate),
        )

    def _warm_signature_matches(self, input_size: int, input_key: Any = None) -> bool:
        stored = getattr(self, "_warm_signature", None)
        if stored is None:
            return False
        current = self._arch_signature(input_size, input_key)
        stored = tuple(stored)
        if stored == current:
            return True
        # Pickled by 1.1 (no n_states/dropout fields): the attributes are restored
        # with the model, so they are the ones its network was built with.
        n = self._ARCH_SIGNATURE_1_1_FIELDS
        return len(stored) == n and stored == current[:n]

    def _check_input_key(self, features: np.ndarray, input_key: Any) -> None:
        """Refuse to map inputs other than those the model was fitted on.

        Checked only when the caller names its inputs and the fit was given a
        key too (a model pickled before 1.2.0, or fitted without a key, is not
        checkable).
        """
        recorded = getattr(self, "fitted_input_key", None)
        if input_key is None or recorded is None or recorded[0] is None:
            return
        width = int(np.shape(features)[-1]) if np.ndim(features) > 1 else 1
        current = (input_key, width)
        if tuple(recorded) != current:
            raise ValueError(
                f"{self.type} model was fitted on input {recorded[0]!r} "
                f"({recorded[1]} features) but is asked to project input "
                f"{input_key!r} ({width} features); a changed feature type or "
                "feature selection needs a refit first."
            )

    def _warm_network(self, input_size: int, input_key: Any = None):
        """The previous fit's network to continue from, or None for a fresh one.

        Only when ``warm_start`` is on, the method trained one before and its
        input width still matches (a changed feature set cannot reuse it).
        The hidden widths must match too, or the configured architecture would
        silently be ignored, and so must ``input_key`` (which features: feature
        type and selected columns), or weights trained on one set of inputs would
        be reused on another of the same width.

        What warm start does NOT carry over: the min-max scaler is refit on every
        call, so warm weights see inputs rescaled to the current data's range; and
        deep-tica keeps mlcolvar's input ``Normalization`` statistics from the
        first fit (mlcolvar does not re-initialise them).
        """
        if not self.warm_start:
            return None
        if not self._warm_signature_matches(input_size, input_key):
            return None
        if self.type == "vampnet":
            net = self.fitted
        elif self.type == "tvae":
            net = getattr(self.model, "_encoder", None)
        elif self.type == "deep-tica":
            net = self.model
        elif self.type == "spib":
            net = self.fitted
        else:
            return None
        if net is None:
            return None
        if self.type != "deep-tica" and self._first_in_features(net) != int(input_size):
            return None
        return net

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
        segment_lengths: Sequence[int],
        input_key: Any = None,
    ):
        """Fit the ML model on new trajectory features.

        features: shape (total_frames, n_features), ordered by walker then time.
        segment_lengths: real frame count of each concatenated walker segment;
            must sum to ``len(features)``. Time-lagged pairs are formed within
            segments only; segments shorter than ``lagtime + 1`` frames are
            dropped from lagged fits with one warning.
        input_key: hashable identity of the inputs (e.g. feature type and selected
            columns). Used only by ``warm_start``: a change forces a fresh network.
        """
        self.ensure_config_defaults()
        input_size = features.shape[-1]
        segment_lengths = [int(n) for n in segment_lengths]
        _split(features, segment_lengths)  # validate before any training work
        n_frames = len(features)
        self.last_fit_info = {}

        if self.type == "random":
            # A fixed random map: drawn and scaled ONCE. Later refits must not
            # touch it, or the null arm would change its latent space mid-run.
            if self.random_matrix is not None:
                if self.random_matrix.shape[0] != input_size:
                    raise ValueError(
                        f"space_mode random was fitted on {self.random_matrix.shape[0]} "
                        f"features but is refit with {input_size}; the fixed random "
                        "projection cannot change its input."
                    )
                self.last_fit_info = {"noop": True}
                self.fitted_input_key = (input_key, int(input_size))
                return
            self.scaler.fit(features)
            rng = np.random.default_rng(self.seed)
            self.random_matrix = rng.standard_normal((input_size, self.latent_dim))
            self.fitted_input_key = (input_key, int(input_size))
            return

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

        warm_net = self._warm_network(input_size, input_key)
        if self.warm_start and self.type in ("tvae", "deep-tica", "vampnet", "spib"):
            self.last_fit_info["warm_started"] = warm_net is not None

        # Scale the features
        self.scaler.fit(features)
        scaled_features = self.scaler.transform(features)
        if self.type in ("tvae", "deep-tica", "vampnet", "spib"):
            scaled_features = self._torch_features(scaled_features)

        # Lagged objectives need continuous per-walker trajectories: split by the
        # recorded segment lengths so no pair straddles two walkers.
        traj_list: list[np.ndarray] = []
        if self.type in _LAGGED_MODES:
            segments = _split(scaled_features, segment_lengths)
            traj_list = _lagged_segments(
                segments, self.lagtime, warn=not self.short_segments_warned
            )
            if len(traj_list) < len(segments):
                self.short_segments_warned = True

        if self.type == "tvae":
            import torch
            from deeptime.decomposition.deep import TVAE
            from deeptime.util.data import TrajectoryDataset

            from .tvae import TVAEBottleneckDecoder, TVAEBottleneckEncoder

            if warm_net is not None:
                encoder = self.model._encoder.to(self.device)
                decoder = self.model._decoder.to(self.device)
            else:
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
            loader_train = _pair_loader(dataset, self._batch_size(n_frames), shuffle=False)

            self.model.fit(loader_train, n_epochs=self.epochs)
            losses = self.model.train_losses
            if len(losses):
                self.last_fit_info["loss_final"] = float(losses[-1][1])

            fitted = self.model.fetch_model().copy()
            self.fitted = fitted.encoder.eval().to('cpu')

        elif self.type == "tica":
            # Time-lagged pairs the TICA estimator is (or would be) fitted on: the
            # very segments passed to it, each giving len - lagtime pairs.
            n_pairs = int(sum(len(t) - self.lagtime for t in traj_list))
            self.last_fit_info["n_pairs"] = n_pairs
            if self._tica_delayed(n_pairs, input_size):
                from sklearn.decomposition import PCA

                logging.info(
                    "TICA fit delayed: %d lagged pairs (lag %d, %d frames) < "
                    "tica_min_frames_per_feature %g x %d features; interim PCA map "
                    "until there are %d pairs.",
                    n_pairs,
                    self.lagtime,
                    n_frames,
                    self.tica_min_frames_per_feature,
                    input_size,
                    int(np.ceil(self.tica_min_frames_per_feature * input_size)),
                )
                self.model = PCA(n_components=self.latent_dim)
                self.model.fit(scaled_features)
                self.interim_pca = True
                self.last_fit_info["tica_delayed"] = True
            else:
                self.model = self._fit_tica(traj_list)
                self.interim_pca = False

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

            if warm_net is None:
                self.model = DeepTICA(
                    layers=[input_size, *self.deep_tica_hidden_dims, self.latent_dim]
                )

            import warnings

            logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

            trainer = pl.Trainer(
                max_epochs=self.epochs,
                enable_checkpointing=False,
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            if self.warm_start:
                # The train/validation split and batch order must not depend on
                # whether a network was just initialised (which draws from the
                # RNG): reseed so a warm and a cold fit see the same split.
                # (mlcolvar re-estimates the closed-form TICA head on the
                # validation split, so a different split alone moves the map.)
                torch.manual_seed(self.seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                trainer.fit(self.model, datamodule)
            for key in ("train_loss", "train_loss_epoch", "loss"):
                value = trainer.callback_metrics.get(key)
                if value is not None:
                    self.last_fit_info["loss_final"] = float(value)
                    break

        elif self.type == "vampnet":
            import torch
            from deeptime.decomposition.deep import VAMPNet
            from deeptime.util.data import TrajectoryDataset
            from deeptime.util.torch import MLP

            if warm_net is not None:
                lobe = warm_net.train().to(self.device)
            else:
                lobe = MLP(
                    units=[input_size, *self.encoder_hidden_dims, self.latent_dim],
                    nonlinearity=torch.nn.SiLU,
                ).to(self.device)
            vampnet = VAMPNet(
                lobe=lobe, learning_rate=self.learning_rate, device=self.device
            )
            dataset = TrajectoryDataset.from_trajectories(self.lagtime, traj_list)
            loader_train = _pair_loader(dataset, self._batch_size(n_frames), shuffle=True)
            if self.warm_start:
                # Batch order independent of whether a lobe was just initialised.
                torch.manual_seed(self.seed)
            self.model = vampnet.fit(loader_train, n_epochs=self.epochs).fetch_model()
            self.fitted = lobe.eval().to("cpu")
            scores = vampnet.train_scores
            if len(scores):
                # deeptime's loss is -VAMP-2 (with the constant 1) on the last batch.
                self.last_fit_info["loss_final"] = -float(scores[-1][1])
            # Trained AFTER the 2-D lobe and only on request, so the `vampnet`
            # arm's lobe sees exactly the RNG stream and data it always did.
            self.state_net = (
                self._fit_state_net(input_size, traj_list, n_frames)
                if self.vampnet_state_head
                else None
            )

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
                refine_tol=self.spib_refine_tol,
                refine_fix=self.spib_refine_fix,
                kmeans_threads=self.spib_kmeans_threads,
                encoder=warm_net,
            )
            if self.spib_info.get("loss_final") is not None:
                self.last_fit_info["loss_final"] = float(self.spib_info["loss_final"])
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

        if self.type == "deep-tica":
            # Final-epoch eigenvalues of the training and validation splits
            # (mlcolvar logs them; read-only, for the refit health check).
            def metric(name: str):
                for key in (f"{name}_epoch", name):
                    value = trainer.callback_metrics.get(key)
                    if value is not None:
                        return float(value)
                return None

            for split in ("train", "valid"):
                values = [metric(f"{split}_eigval_{i + 1}") for i in range(self.latent_dim)]
                if values and all(v is not None for v in values):
                    self.last_fit_info[f"{split}_eigvals"] = values

        if self.type in ("tvae", "deep-tica", "vampnet", "spib"):
            # What a later warm-started refit may continue from.
            self._warm_signature = self._arch_signature(input_size, input_key)
        self.fitted_input_key = (input_key, int(input_size))

    def _tica_delayed(self, n_pairs: int, input_size: int) -> bool:
        """tica_min_frames_per_feature: no TICA fit yet and too few lagged pairs
        per feature for one (the option counts pairs for TICA)."""
        threshold = getattr(self, "tica_min_frames_per_feature", None)
        if threshold is None:
            return False
        if self.model is not None and not getattr(self, "interim_pca", False):
            return False  # a TICA map exists: only the FIRST fit is delayed
        return n_pairs < threshold * input_size

    def _fit_tica(self, traj_list):
        """Fitted deeptime TICA estimator on the (scaled, lagged) segments."""
        from deeptime.decomposition import TICA

        if getattr(self, "tica_var_cutoff", None) is None:
            model = TICA(dim=self.latent_dim, lagtime=self.lagtime)
            model.fit(traj_list)
        else:
            # Regularised whitening: deeptime's C0 eigenvalue cutoff ``epsilon``
            # chosen so the kept directions carry tica_var_cutoff of the variance.
            # (deeptime's own ``var_cutoff`` selects the OUTPUT dimension and
            # overrides ``dim``; it would change latent_dim, so it is not used.)
            from deeptime.util.types import to_dataset

            pairs = to_dataset(traj_list, lagtime=self.lagtime)[:]
            cov = TICA.covariance_estimator(lagtime=self.lagtime).partial_fit(pairs)
            cov = cov.fetch_model()
            epsilon = _c0_epsilon(cov.cov_00, self.tica_var_cutoff, self.latent_dim)
            model = TICA(dim=self.latent_dim, lagtime=self.lagtime, epsilon=epsilon)
            model.fit_from_covariances(cov)
        return model

    def _linear_kind(self) -> str | None:
        """Which linear map projects: ``pca`` (also tica's interim map), ``tica``."""
        if self.type == "pca" or (self.type == "tica" and getattr(self, "interim_pca", False)):
            return "pca"
        if self.type == "tica":
            return "tica"
        return None

    def _fit_state_net(self, input_size: int, traj_list, n_frames: int):
        """Softmax VAMPNet over ``vampnet_n_states`` states (Kleiman & Shukla 2023).

        Same hidden layers, lag, epochs, learning rate and batches as the 2-D lobe;
        a separate network because the 2-D lobe is a continuous coordinate, not a
        state assignment. Seeded on its own (``seed + 1``) so it is reproducible.
        """
        import torch
        from deeptime.decomposition.deep import VAMPNet
        from deeptime.util.data import TrajectoryDataset
        from deeptime.util.torch import MLP

        import time

        start = time.perf_counter()
        torch.manual_seed(self.seed + 1)
        previous = self.state_net
        if (
            self.warm_start
            and previous is not None
            and self.last_fit_info.get("warm_started")
            and self._first_in_features(previous) == int(input_size)
        ):
            net = previous.train().to(self.device)
        else:
            net = torch.nn.Sequential(
                MLP(
                    units=[input_size, *self.encoder_hidden_dims, self.vampnet_n_states],
                    nonlinearity=torch.nn.SiLU,
                ),
                torch.nn.Softmax(dim=1),
            ).to(self.device)
        estimator = VAMPNet(lobe=net, learning_rate=self.learning_rate, device=self.device)
        dataset = TrajectoryDataset.from_trajectories(self.lagtime, traj_list)
        loader = _pair_loader(dataset, self._batch_size(n_frames), shuffle=True)
        estimator.fit(loader, n_epochs=self.epochs)
        scores = estimator.train_scores
        if len(scores):
            self.last_fit_info["state_net_loss_final"] = -float(scores[-1][1])
        self.last_fit_info["state_net_seconds"] = time.perf_counter() - start
        return net.eval().to("cpu")

    def state_probabilities(
        self, features: np.ndarray, input_key: Any = None
    ) -> np.ndarray:
        """Soft assignment ``(n_frames, vampnet_n_states)`` of each frame to the
        states of the softmax VAMPNet. Rows sum to 1. ``input_key``: as for
        :meth:`project`."""
        self.ensure_config_defaults()
        self._check_input_key(features, input_key)
        if self.state_net is None:
            raise RuntimeError(
                "No state network: state_probabilities needs space_mode vampnet "
                "fitted with vampnet_state_head (spawn_scheme: entropy)."
            )
        import torch

        scaled = self._torch_features(self.scaler.transform(features))
        out = []
        with torch.no_grad():
            for start in range(0, len(scaled), 20_000):
                chunk = torch.as_tensor(scaled[start : start + 20_000], dtype=torch.float32)
                out.append(self.state_net(chunk).numpy())
        if not out:
            return np.empty((0, self.vampnet_n_states))
        return np.concatenate(out).astype(np.float64)

    # ------------------------------------------------------------------ #
    # Per-refit diagnostics (read-only: they never change the model).
    # ------------------------------------------------------------------ #

    def fit_diagnostics(
        self, features: np.ndarray, segment_lengths: Sequence[int], heldout: bool = True
    ) -> dict[str, Any]:
        """``score_name``, ``score``, ``loss_final`` and the health facts of the last fit.

        ``score`` is the explained-variance-ratio sum for pca (and tica's interim
        PCA map) and, for every other method, the VAMP-2 score (sum of squared
        singular values, no constant 1) of the latent on the training pairs at
        ``lagtime``. ``loss_final`` is the last training-batch loss of iterative
        methods (None otherwise). ``score_heldout`` (see :meth:`heldout_score`),
        ``n_states`` (spib: states left after refinement) and ``warm_started``
        (deep methods: 1 if the fit continued from the previous weights) are None
        where they do not apply. ``heldout=False`` skips the held-out diagnostic
        fit of pca / tica (``score_heldout`` None; deep-tica's comes free from its
        validation split and is still reported).
        """
        self.ensure_config_defaults()
        info = {
            "score_name": "NA",
            "score": None,
            "loss_final": self.last_fit_info.get("loss_final"),
            "score_heldout": None,
            "n_states": None,
            "warm_started": None,
        }
        if self.type == "spib" and getattr(self, "spib_info", None):
            info["n_states"] = self.spib_info.get("n_states_final")
        if self.type in ("tvae", "deep-tica", "vampnet", "spib"):
            info["warm_started"] = int(bool(self.last_fit_info.get("warm_started", False)))
        try:
            if heldout or self.type == "deep-tica":
                info["score_heldout"] = self.heldout_score(features, segment_lengths)
        except Exception as exc:  # noqa: BLE001 - a diagnostic never stops a run
            logging.warning("held-out score failed: %s", exc)
        if self._linear_kind() == "pca":
            info["score_name"] = "explained_variance_ratio_sum"
            info["score"] = float(np.sum(self.model.explained_variance_ratio_))
            return info
        from .feature_selection import vamp2_score

        latent = np.asarray(self.project(features), dtype=float)
        if latent.ndim == 1:
            latent = latent.reshape(-1, 1)
        trajs = [t for t in _split(latent, segment_lengths) if len(t) > self.lagtime]
        info["score_name"] = "vamp2_latent"
        if trajs:
            try:
                info["score"] = vamp2_score(trajs, self.lagtime)
            except (ValueError, np.linalg.LinAlgError):
                info["score"] = None
        return info

    def heldout_score(
        self, features: np.ndarray, segment_lengths: Sequence[int]
    ) -> float | None:
        """The training score's counterpart on frames the model was not fitted on.

        pca / tica: a separate diagnostic model (own min-max scaler, same
        estimator settings) is fitted on the oldest segments holding ~80 % of the
        frames (:func:`_heldout_split`) and scored on the newest ones -- tica by
        the VAMP-2 of its latent on the held-out segments, pca by the fraction of
        the held-out (mean-free) variance its components capture. None with fewer
        than 2 segments. It consumes no global RNG and leaves this model as it is.
        deep-tica: the trainer's own validation split, sum of the squared
        final-epoch validation eigenvalues (``-valid_loss``). Other methods have
        no validation split: None.
        """
        if self.type == "deep-tica":
            valid = self.last_fit_info.get("valid_eigvals")
            return None if not valid else float(sum(v * v for v in valid))
        kind = self._linear_kind()
        split = _heldout_split(segment_lengths)
        if kind is None or split is None:
            return None
        segments = _split(np.asarray(features, dtype=float), segment_lengths)
        train_segments, held_segments = segments[:split], segments[split:]
        with _preserved_rng():
            scaler = TrajectoryScaler("minmax")
            scaler.fit(np.vstack(train_segments))
            if kind == "pca":
                from sklearn.decomposition import PCA

                pca = PCA(n_components=self.latent_dim)
                pca.fit(scaler.transform(np.vstack(train_segments)))
                held = scaler.transform(np.vstack(held_segments))
                held = held - held.mean(axis=0)
                total = float(np.sum(held**2))
                if total <= 0:
                    return None
                return float(np.sum((held @ pca.components_.T) ** 2) / total)
            from .feature_selection import vamp2_score

            train = [scaler.transform(s) for s in train_segments if len(s) > self.lagtime]
            held = [s for s in held_segments if len(s) > self.lagtime]
            if not train or not held:
                return None
            estimator = self._fit_tica(train)
            latent = [estimator.transform(scaler.transform(s)) for s in held]
            return float(vamp2_score(latent, self.lagtime))

    def _linear_weights(self) -> np.ndarray | None:
        """(latent_dim, n_inputs) map from scaled inputs to latent, if linear."""
        if self.type == "random":
            return np.asarray(self.random_matrix, dtype=float).T
        if self._linear_kind() == "pca":
            return np.asarray(self.model.components_, dtype=float)
        if self.type == "tica":
            coeffs = self.model.fetch_model().instantaneous_coefficients
            return np.asarray(coeffs[:, : self.latent_dim], dtype=float).T
        return None

    def _latent_torch(self, tensor):
        if self.type == "tvae":
            return self.fitted(tensor)[0]
        if self.type == "spib":
            return self.fitted(tensor)[0]
        if self.type == "vampnet":
            return self.fitted(tensor)
        if self.type == "deep-tica":
            return self.model(tensor)
        raise ValueError(f"space_mode {self.type!r} has no differentiable latent")

    def saliency(
        self, features: np.ndarray, top_k: int = 50, max_frames: int = 5000
    ) -> dict[str, Any]:
        """Input features that drive each latent coordinate.

        Linear methods (pca, tica, random): the loading of each scaled input.
        Deep methods: mean absolute gradient of each latent coordinate w.r.t. the
        scaled inputs over at most ``max_frames`` evenly subsampled frames.
        Returns ``kind`` and ``(latent_dim, top_k)`` arrays ``indices`` (input
        columns, sorted by decreasing magnitude) and ``values``.
        """
        from .diagnostics import even_subsample, top_k_by_magnitude

        self.ensure_config_defaults()
        weights = self._linear_weights()
        if weights is not None:
            kind = "loading"
        else:
            import torch

            rows = even_subsample(len(features), max_frames)
            scaled = self._torch_features(self.scaler.transform(np.asarray(features)[rows]))
            net = self.model if self.type == "deep-tica" else self.fitted
            if hasattr(net, "eval"):
                net.eval()
            try:
                device = next(net.parameters()).device
            except (StopIteration, AttributeError):
                device = torch.device("cpu")
            x = torch.as_tensor(scaled, dtype=torch.float32, device=device)
            x.requires_grad_(True)
            z = self._latent_torch(x)
            grads = []
            for k in range(z.shape[1]):
                (g,) = torch.autograd.grad(z[:, k].sum(), x, retain_graph=True)
                grads.append(g.abs().mean(dim=0).detach().cpu().numpy())
            weights = np.vstack(grads)
            kind = "mean_abs_grad"
        indices, values = top_k_by_magnitude(weights, top_k)
        return {"kind": kind, "indices": indices, "values": values}

    def project(self, features: np.ndarray, input_key: Any = None) -> np.ndarray:
        """Project scaled features into latent space.

        ``input_key``: identity of these inputs (as passed to :meth:`fit`). When
        given, and the fit recorded one, a mismatch of key or width raises
        ``ValueError`` instead of mapping inputs the model was not trained on.
        """
        self.ensure_config_defaults()
        self._check_input_key(features, input_key)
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
        elif self.type == "pca" or (self.type == "tica" and self.interim_pca):
            projected = self.model.transform(scaled)
        elif self.type == "random":
            projected = np.asarray(scaled, dtype=float) @ self.random_matrix
        elif self.type == "tica":
            # TICA transform takes a list of trajs
            projected = self.model.transform([scaled])[0]
        else:
            projected = scaled  # fallback

        return projected
