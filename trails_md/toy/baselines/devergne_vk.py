"""Devergne, Kostic, Pontil & Parrinello, PNAS 123, e2524602123 (2026): Kolmogorov bias + OPES-Explore,
run through the authors' code.

Protocol (one seed = one network, as in the paper's 50-model ensembles):
1. Unbiased run of one walker from the start basin (``unbiased_frac`` of the budget).
2. Train ``mlcolvar.cvs.generator.Generator`` from the authors' mlcolvar fork
   (github.com/DevergneTimothee/mlcolvar) on the observed features, with the hyperparameters of their
   example notebook (github.com/DevergneTimothee/SeedsExploration, example/minimal_example.ipynb):
   layers [m, 20, 20, 1], tanh, eta 0.05, r 1, alpha 50, Adam lr 5e-4, weight decay 1e-5, exp(-z)
   post-processing; trace it to TorchScript ("trivial" model) as they do.
3. Scale the bias as in their notebook: lambda = BARRIER / (max - min of the bias over the training
   data), offset = lambda * max, with their ``BiasModel`` (copied below).
4. Biased run of the same walker for the rest of the budget with their PLUMED input: the authors'
   PYTORCH_MODEL_BIAS action (_plumed/pytorch_model_bias.cpp, LGPL, from their repository) +
   CUSTOM shift + BIASVALUE, and OPES_METAD_EXPLORE on the network output (PACE 500, BARRIER).

The only deviations: the dynamics are our overdamped toy engine (driven through PLUMED's Python API,
see plumed_bridge.py) instead of PLUMED's ves_md_linearexpansion, and the network input is the
landscape's observed features with friction sqrt(D0) per feature.

Optional dependencies: torch, lightning, the authors' mlcolvar fork, PLUMED with libtorch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from .common import make_sim
from .plumed_bridge import PlumedForce, compiled_action


def _bias_model_cls():
    import torch

    class BiasModel(torch.nn.Module):  # verbatim logic of the authors' notebook (print removed)
        def __init__(self, input_model, e=1e-6, l=1) -> None:
            super().__init__()
            self.input_model = input_model
            self.l = l
            if type(e) is not torch.Tensor:
                e = torch.tensor([e], dtype=torch.float32, device=torch.device("cpu"))
            self.e = e.to("cpu")

        def forward(self, x):
            x.requires_grad = True
            q = self.input_model(x)
            grad_outputs = torch.ones_like(q, device="cpu", dtype=torch.float32)
            grads = torch.autograd.grad(q, x, grad_outputs, retain_graph=True)[0]
            grads_squared = torch.sum(torch.pow(grads, 2), 1)
            bias = -self.l * (torch.log(grads_squared + self.e) - torch.log(self.e))
            return bias

    return BiasModel


def train_generator(obs, seed, workdir, kT=1.0, D0=1.0, epochs=2000, hidden=(20, 20), eta=0.05, alpha=50.0,
                    barrier=10.0, eps=1e-7):
    """Train the authors' Generator on ``obs`` (N, m); returns (traced model path, lambda, offset)."""
    import lightning
    import torch
    from mlcolvar.cvs.generator import Generator
    from mlcolvar.data import DictDataset, DictModule

    torch.manual_seed(int(seed))
    torch.set_num_threads(1)
    m = obs.shape[1]
    data = torch.tensor(obs, dtype=torch.float32)
    dataset = DictDataset({"data": data, "weights": torch.ones(len(data)), "labels": torch.zeros(len(data))})

    class exp_PostProc(torch.nn.Module):
        def forward(self, input):
            return torch.exp(-input)

    friction = torch.full((m,), float(np.sqrt(D0)), dtype=torch.float32)
    options = {"nn": {"activation": "tanh"}, "optimizer": {"lr": 5e-4, "weight_decay": 1e-5}}
    model = Generator(layers=[m, *hidden, 1], eta=eta, r=1, alpha=alpha, friction=friction, options=options)
    model.post_processing = exp_PostProc()
    dm = DictModule(dataset, lengths=[0.8, 0.2])
    trainer = lightning.Trainer(max_epochs=epochs, enable_checkpointing=False, limit_val_batches=0,
                                num_sanity_val_steps=0, logger=False, enable_progress_bar=False,
                                enable_model_summary=False, accelerator="cpu", devices=1)
    trainer.fit(model, dm)
    model = model.to("cpu").eval()
    path = os.path.join(workdir, "model_trivial.pt")
    model.to_torchscript(file_path=path, method="trace")
    # authors' convert_model: reload, trace again, save
    loaded = torch.jit.load(path).to(torch.float32)
    fake = torch.rand(1, m, dtype=torch.float32)
    loaded(fake)
    torch.jit.save(torch.jit.trace(loaded, fake), path)
    BiasModel = _bias_model_cls()
    b = BiasModel(model, l=1, e=eps)(data.clone()).detach()
    lam = float(barrier / (b.max() - b.min()))
    offset = float(lam * b.max())
    return path, lam, offset


def train_in_subprocess(obs, seed, workdir, **kw):
    """Run ``train_generator`` in a fresh interpreter. The process that drives PLUMED must not import
    the torch Python module: libtorch autograd inside PLUMED then dispatches to torch's Python engine
    and aborts ("autograd engine was called while holding the GIL")."""
    np.save(os.path.join(workdir, "train_obs.npy"), obs)
    with open(os.path.join(workdir, "train_args.json"), "w") as f:
        json.dump(dict(seed=int(seed), **kw), f)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-m", "trails_md.toy.baselines.devergne_vk", workdir], env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Generator training failed:\n{r.stderr[-3000:]}")
    with open(os.path.join(workdir, "train_out.json")) as f:
        out = json.load(f)
    return out["path"], out["lam"], out["offset"]


def dv_plumed_lines(m, model_path, lam, offset, barrier, pace, eps, action_so, kernels_file):
    feat_lines, args = PlumedForce.feature_args(m)
    return [
        "UNITS NATURAL",
        f"LOAD FILE={action_so}",
        *feat_lines,
        f"z: PYTORCH_MODEL_BIAS FILE={model_path} ARG={args} LAMBDA={float(lam):.12g} EPSILON={float(eps):.12g}",
        f"bias: CUSTOM ARG=z.bias-0 VAR=a PERIODIC=NO FUNC=-a-({float(offset):.12g})",
        "bias_potential: BIASVALUE ARG=bias",
        f"opesf: OPES_METAD_EXPLORE ARG=z.node-0 PACE={int(pace)} BARRIER={float(barrier):.12g} FILE={kernels_file}",
    ]


def run_devergne_vk(land, budget_steps, rng, barrier_kT: float = 10.0, unbiased_frac: float = 0.1, pace: int = 500,
                    epochs: int = 2000, n_train: int = 5000, eps: float = 1e-7, scheme: str = "overdamped", dt=None,
                    gamma=None, seg_steps=None, stride=None, keep_obs=True, seed=None):
    sim = make_sim(land, budget_steps, rng, "devergne_vk", seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(barrier_kT=barrier_kT, unbiased_frac=unbiased_frac, pace=pace, epochs=epochs,
                               n_train=n_train, code="mlcolvar fork + SeedsExploration PLUMED input"))
    barrier = barrier_kT * land.kT
    n_unb = max(sim.seg_steps, int(unbiased_frac * budget_steps))
    res = sim.swarm(land.start_state()[None], n_unb, stride=max(1, n_unb // n_train))
    obs = res.obs[0]
    with tempfile.TemporaryDirectory(prefix="dv_") as wd:
        seed_t = int(rng.integers(2**31 - 1))
        path, lam, offset = train_in_subprocess(obs, seed_t, wd, kT=land.kT, D0=land.D0, epochs=epochs,
                                                barrier=barrier, eps=eps)
        sim.record.params.update(lam=lam, offset=offset)
        lines = dv_plumed_lines(obs.shape[1], path, lam, offset, barrier, pace, eps, compiled_action(),
                                os.path.join(wd, "Kernels.data"))
        force = PlumedForce(land, lines, sim.dt, wd, obs.shape[1])
        parents = res.last_refs()
        x = res.x[:, -1]
        while sim.remaining > 0:
            r = sim.swarm(x, sim.seg_steps, parents=parents, extra_force=force)
            x, parents = r.x[:, -1], r.last_refs()
        force.finalize()
    return sim.record


if __name__ == "__main__":  # training worker for train_in_subprocess
    import warnings

    warnings.filterwarnings("ignore")
    _wd = sys.argv[1]
    _obs = np.load(os.path.join(_wd, "train_obs.npy"))
    with open(os.path.join(_wd, "train_args.json")) as _f:
        _kw = json.load(_f)
    _p, _l, _o = train_generator(_obs, workdir=_wd, **_kw)
    with open(os.path.join(_wd, "train_out.json"), "w") as _f:
        json.dump(dict(path=_p, lam=_l, offset=_o), _f)
