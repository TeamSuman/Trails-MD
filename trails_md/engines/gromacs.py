"""GROMACS MD engine for Trails-MD.

Runs production MD using the GROMACS ``gmx`` binary (``grompp`` + ``mdrun``)
via subprocess.  The engine writes GROMACS XTC trajectories natively — no
post-run format conversion is needed.

Start coordinates accepted by ``run_production`` can be:

* A file path (str or Path) pointing to a GROMACS GRO / PDB file.
* A dict ``{"positions": <OpenMM Quantity>, "box_vectors": ...}`` as returned
  by ``FeatureExtractor.extract_positions_by_indices``.  The engine converts
  the OpenMM-unit positions to Angstroms, loads atom metadata from the
  original GRO template via MDAnalysis, and writes a fresh GRO file.

The two-step GROMACS pipeline is:

1. ``gmx grompp``  — preprocesses MDP + GRO + TOP into a run-input TPR.
2. ``gmx mdrun``   — executes the production run and writes XTC.

GPU device isolation uses the ``CUDA_VISIBLE_DEVICES`` environment variable,
which GROMACS respects automatically.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .base import MDEngine, box_vectors_to_abc_angles, md_subprocess_timeout
from .head_cores_exec import exec_prefix as head_cores_exec_prefix

NTOMP_UNSET = "unset (mdrun chooses)"


class GromacsEngine(MDEngine):
    """GROMACS pmemd-based implementation of MDEngine strategy.

    Parameters
    ----------
    temperature:
        Target temperature in Kelvin (default 300 K).
    pressure:
        Reference pressure in bar (default 1.0 bar).
    dt:
        Integration timestep in picoseconds (default 0.002 ps).
    npt:
        Run under constant pressure (NPT) using Parrinello-Rahman if True,
        else NVT.
    gromacs_executable:
        Name or full path of the GROMACS driver binary
        (default ``"gmx"``).  Use ``"gmx_mpi"`` for MPI builds.
    gromacs_include_dir:
        Optional path added to ``GMXLIB`` so that ``grompp`` can find custom
        force-field files.  Standard GROMACS force fields are found
        automatically via the binary installation.
    """

    def __init__(
        self,
        temperature: float = 300.0,
        pressure: float = 1.0,
        dt: float = 0.002,
        npt: bool = False,
        gromacs_executable: str = "gmx",
        gromacs_include_dir: str | None = None,
        gromacs_mdrun_nb: str | None = None,
        gromacs_mdrun_pme: str | None = None,
        gromacs_mdrun_update: str | None = None,
        gromacs_mdrun_bonded: str | None = None,
        gromacs_mdrun_pin: str | None = None,
        gromacs_mdrun_ntmpi: int = 1,
        gromacs_mdrun_ntomp: int | None = None,
        gromacs_mdrun_extra_args: list[str] | None = None,
        gromacs_mdrun_launcher: list[str] | None = None,
        gromacs_grompp_maxwarn: int = 0,
        **kwargs,  # absorb OpenMM / Amber specific kwargs
    ):
        self.temperature = temperature
        self.pressure = pressure
        self.dt = dt
        self.npt = npt
        self.gromacs_executable = gromacs_executable
        self.gromacs_include_dir = gromacs_include_dir
        self.gromacs_mdrun_nb = gromacs_mdrun_nb
        self.gromacs_mdrun_pme = gromacs_mdrun_pme
        self.gromacs_mdrun_update = gromacs_mdrun_update
        self.gromacs_mdrun_bonded = gromacs_mdrun_bonded
        self.gromacs_mdrun_pin = gromacs_mdrun_pin
        self.gromacs_mdrun_ntmpi = gromacs_mdrun_ntmpi
        self.gromacs_mdrun_ntomp = gromacs_mdrun_ntomp
        self.gromacs_mdrun_extra_args = list(gromacs_mdrun_extra_args or [])
        self.gromacs_mdrun_launcher = [str(x) for x in (gromacs_mdrun_launcher or [])]
        self.gromacs_grompp_maxwarn = int(gromacs_grompp_maxwarn)
        self.seed: int | None = kwargs.get("seed", None)

        # Set after prepare()
        self.topology_file: Path | None = None
        self.start_coords_file: Path | None = None
        self.mdp_template: Path | None = None
        self.positions: str | None = None  # str path for first-iteration walkers

    # ------------------------------------------------------------------
    # MDEngine interface
    # ------------------------------------------------------------------

    def prepare(self, conf: Path, top: Path, system_file: Path | None = None) -> None:
        """Validate GROMACS input files and store run-time parameters.

        Parameters
        ----------
        conf:
            Path to the starting GRO / PDB coordinate file.
        top:
            Path to the GROMACS topology (``.top``) file.
        system_file:
            Optional path to a custom MDP template file.  Placeholders
            ``{steps}``, ``{dt}``, ``{temp}``, ``{stride}``, ``{pressure}``,
            ``{pcoupl}``, ``{gen_vel}`` are substituted at run time.
            If omitted a built-in default MDP is generated.
        """
        self.topology_file = Path(top)
        self.start_coords_file = Path(conf)
        self.mdp_template = Path(system_file) if system_file is not None else None

        if not self.topology_file.exists():
            raise FileNotFoundError(
                f"GROMACS topology file not found: {self.topology_file}"
            )
        if not self.start_coords_file.exists():
            raise FileNotFoundError(
                f"GROMACS coordinate file not found: {self.start_coords_file}"
            )
        if self.mdp_template is not None and not self.mdp_template.exists():
            raise FileNotFoundError(f"MDP template file not found: {self.mdp_template}")

        # Expose the initial coordinate path so the runner can seed walkers
        # (mirrors OpenMMEngine.positions for the first iteration).
        self.positions = str(self.start_coords_file)
        logging.info(
            "GromacsEngine prepared: top=%s  conf=%s  mdp=%s",
            self.topology_file,
            self.start_coords_file,
            self.mdp_template,
        )

    def run_production(
        self,
        run_index: int,
        start_coords,
        steps: int,
        traj_out: Path,
        stride: int,
        device_index: int,
    ) -> bool:
        """Run one segment; on failure quarantine its scratch files.

        Failed walkers' ``_*_<i>.*`` files (``_mdout_<i>.mdp`` included: grompp is
        given ``-po`` so no bare ``mdout.mdp`` is written) and GROMACS backups of
        them (``#_*_<i>.*#``) are moved to ``<iter_dir>/failed_walker_<i>/`` (kept
        for diagnosis, never left loose in ``iter_k/``). The quarantine runs in a
        ``finally``: also when ``_run_production`` raises (the exception then
        propagates as before). See ``_run_production``.
        """
        ok = False
        try:
            ok = self._run_production(
                run_index, start_coords, steps, traj_out, stride, device_index
            )
            return ok
        finally:
            if not ok:
                try:
                    self._quarantine_failed(Path(traj_out), run_index)
                except Exception:  # noqa: BLE001 - never mask the walker's own error
                    logging.exception(
                        "GromacsEngine: quarantine of walker %d's scratch files failed",
                        run_index,
                    )

    @staticmethod
    def _quarantine_failed(traj_out: Path, run_index: int) -> None:
        workdir = traj_out.parent
        patterns = (
            f"_*_{run_index}.*",
            f"_*_{run_index}_prev.*",
            f"#_*_{run_index}.*#",  # GROMACS backups (#name.1#) of the above
            f"#_*_{run_index}_prev.*#",
        )
        scratch = sorted(
            {p for pattern in patterns for p in workdir.glob(pattern) if p.is_file()}
        )
        if traj_out.exists():
            scratch.append(traj_out)
        if not scratch:
            return
        dest = workdir / f"failed_walker_{run_index}"
        dest.mkdir(exist_ok=True)
        for path in scratch:
            shutil.move(str(path), str(dest / path.name))
        logging.error(
            "GromacsEngine: walker %d failed; %d scratch file(s) kept in %s",
            run_index,
            len(scratch),
            dest,
        )

    def _run_production(
        self,
        run_index: int,
        start_coords,
        steps: int,
        traj_out: Path,
        stride: int,
        device_index: int,
    ) -> bool:
        """Execute one grompp + mdrun cycle and write an XTC trajectory.

        Parameters
        ----------
        run_index:
            Walker index used to name per-run scratch files.
        start_coords:
            Either a file path (str / Path) to a GRO file, or a dict
            ``{"positions": ..., "box_vectors": ...}`` with OpenMM-unit data.
        steps:
            Number of MD integration steps.
        traj_out:
            Destination XTC file path (framework convention).
        stride:
            Write a frame every *stride* steps (``nstxout-compressed``).
        device_index:
            CUDA device index, mapped to ``CUDA_VISIBLE_DEVICES``.

        Returns
        -------
        bool
            ``True`` on success, ``False`` if either grompp or mdrun failed.
        """
        traj_out = Path(traj_out)
        workdir = traj_out.parent
        workdir.mkdir(parents=True, exist_ok=True)

        # Remove stale output
        if traj_out.exists():
            traj_out.unlink()

        # ── Prepare GRO start file ────────────────────────────────────────
        gro_start = workdir / f"_start_{run_index}.gro"
        positions, box_vectors = self._split_start_state(start_coords)

        if positions is None:
            # No positions provided: fall back to the prepared coordinates
            shutil.copy(str(self.start_coords_file), str(gro_start))
        elif isinstance(positions, (str, Path)) and Path(str(positions)).exists():
            shutil.copy(str(positions), str(gro_start))
        else:
            # OpenMM-format positions (Quantity in nm) → Angstroms → GRO
            pos_ang = self._openmm_positions_to_angstrom(positions)
            box_ang = self._openmm_box_to_angstrom(box_vectors)
            self._write_gro(str(gro_start), pos_ang, box_ang)

        # ── Write MDP file ────────────────────────────────────────────────
        mdp_file = workdir / f"_md_{run_index}.mdp"
        self._write_mdp(str(mdp_file), steps, stride)

        # ── Scratch output paths ──────────────────────────────────────────
        tpr_file = workdir / f"_run_{run_index}.tpr"
        xtc_tmp = workdir / f"_traj_{run_index}.xtc"
        final_gro = workdir / f"_final_{run_index}.gro"
        edr_file = workdir / f"_run_{run_index}.edr"
        log_file = workdir / f"_run_{run_index}.log"
        # grompp writes mdout.mdp and mdrun writes state.cpt/state_prev.cpt to the
        # *current* directory by default. On an HPC run that is the submit dir, so
        # redirect them into the per-walker workdir (and clean them up below)
        # instead of littering the launch directory.
        mdout_mdp = workdir / f"_mdout_{run_index}.mdp"
        cpt_file = workdir / f"_state_{run_index}.cpt"
        cpt_prev = workdir / f"_state_{run_index}_prev.cpt"

        # ── Build subprocess environment ──────────────────────────────────
        env = os.environ.copy()
        # device_index >= 0 is a local-backend GPU slot to pin to. A negative
        # sentinel means the scheduler already set CUDA_VISIBLE_DEVICES for this
        # array task — inherit it instead of clobbering it to a single device.
        if device_index >= 0:
            env["CUDA_VISIBLE_DEVICES"] = str(device_index)
        if self.gromacs_include_dir:
            existing = env.get("GMXLIB", "")
            env["GMXLIB"] = (
                f"{self.gromacs_include_dir}:{existing}".rstrip(":")
                if existing
                else self.gromacs_include_dir
            )

        # ── Step 1: grompp ────────────────────────────────────────────────
        grompp_cmd = [
            self.gromacs_executable,
            "grompp",
            "-f",
            str(mdp_file),
            "-c",
            str(gro_start),
            "-p",
            str(self.topology_file),
            "-o",
            str(tpr_file),
            "-po",
            str(mdout_mdp),
            "-maxwarn",
            str(self.gromacs_grompp_maxwarn),
        ]

        try:
            grompp_proc = subprocess.run(
                grompp_cmd,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=md_subprocess_timeout(),
            )
            # Surface grompp notes/warnings even on success so silently-tolerated
            # warnings (up to gromacs_grompp_maxwarn) remain visible in the logs.
            if grompp_proc.stderr and grompp_proc.stderr.strip():
                logging.info(
                    "GromacsEngine grompp run %d notes/warnings:\n%s",
                    run_index,
                    grompp_proc.stderr.strip(),
                )
        except subprocess.CalledProcessError as exc:
            logging.error(
                "GromacsEngine grompp run %d failed (exit %d):\n%s",
                run_index,
                exc.returncode,
                exc.stderr,
            )
            return False
        except subprocess.TimeoutExpired:
            logging.error(
                "GromacsEngine grompp run %d timed out after %ss.",
                run_index,
                md_subprocess_timeout(),
            )
            return False
        except FileNotFoundError:
            logging.error(
                "GromacsEngine: executable %r not found on PATH.",
                self.gromacs_executable,
            )
            return False

        # ── Step 2: mdrun ─────────────────────────────────────────────────
        mdrun_cmd = [
            *self.gromacs_mdrun_launcher,  # prefix applies to mdrun only, not grompp
            # execution.head_process_cores: on the head node, keep mdrun off the
            # head's cores (empty, i.e. no change, unless the head exported them).
            *head_cores_exec_prefix(),
            self.gromacs_executable,
            "mdrun",
            "-s",
            str(tpr_file),
            "-x",
            str(xtc_tmp),
            "-c",
            str(final_gro),
            "-e",
            str(edr_file),
            "-g",
            str(log_file),
            "-cpo",
            str(cpt_file),
        ]
        mdrun_cmd.extend(self._mdrun_option_args())

        try:
            subprocess.run(
                mdrun_cmd,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=md_subprocess_timeout(),
            )
        except subprocess.CalledProcessError as exc:
            logging.error(
                "GromacsEngine mdrun run %d failed (exit %d):\n%s",
                run_index,
                exc.returncode,
                exc.stderr,
            )
            return False
        except subprocess.TimeoutExpired:
            logging.error(
                "GromacsEngine mdrun run %d timed out after %ss.",
                run_index,
                md_subprocess_timeout(),
            )
            return False
        except FileNotFoundError:
            logging.error(
                "GromacsEngine: executable %r not found on PATH.",
                self.gromacs_executable,
            )
            return False

        # ── Move XTC to canonical output path ─────────────────────────────
        shutil.move(str(xtc_tmp), str(traj_out))

        # ── Clean up scratch files ────────────────────────────────────────
        for path in (
            gro_start,
            mdp_file,
            tpr_file,
            final_gro,
            edr_file,
            log_file,
            mdout_mdp,
            cpt_file,
            cpt_prev,
        ):
            if path.exists():
                path.unlink()

        return True

    def resolve_ntomp(self) -> tuple[int | None, str]:
        """(``-ntomp`` value, where it came from), without logging.

        Source: ``"gromacs_mdrun_ntomp"`` (the config), an environment fallback
        ``"OMP_NUM_THREADS"`` / ``"SLURM_CPUS_PER_TASK"``, or :data:`NTOMP_UNSET`.
        """
        if self.gromacs_mdrun_ntomp is not None:
            return int(self.gromacs_mdrun_ntomp), "gromacs_mdrun_ntomp"
        for var in ("OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
            value = os.environ.get(var)
            if value and value.isdigit() and int(value) > 0:
                return int(value), var
        return None, NTOMP_UNSET

    def _resolve_ntomp(self) -> int | None:
        """OpenMP thread count for ``mdrun -ntomp``.

        An explicit ``gromacs_mdrun_ntomp`` always wins. Otherwise derive it from
        the environment the walker runs in -- ``OMP_NUM_THREADS`` or the
        scheduler's ``SLURM_CPUS_PER_TASK`` -- so a walker respects its per-task
        CPU allocation instead of letting ``mdrun`` grab every core on the node
        (which oversubscribes badly when several walkers share a node). Returns
        ``None`` (leave it to ``mdrun``) only when no hint is available.

        An environment fallback is logged here at DEBUG, naming the value and the
        variable: this runs in the walker, once per segment, and a non-persistent
        worker is a new process every iteration, so a WARNING here would repeat per
        walker and iteration. The WARNING is the head's, once per run start, in the
        run header (:func:`trails_md.provenance.log_header`), which resolves the
        same environment the local backend's walkers inherit. Set
        ``gromacs_mdrun_ntomp`` to make the thread count explicit.
        """
        value, source = self.resolve_ntomp()
        if value is not None and source != "gromacs_mdrun_ntomp":
            logging.debug(
                "GromacsEngine: engine.gromacs_mdrun_ntomp is not set; using mdrun "
                "-ntomp %d from %s in the environment.",
                value,
                source,
            )
        return value

    def _mdrun_option_args(self) -> list[str]:
        args = ["-ntmpi", str(self.gromacs_mdrun_ntmpi)]
        ntomp = self._resolve_ntomp()
        if ntomp is not None:
            args.extend(["-ntomp", str(ntomp)])
        for flag, value in (
            ("-nb", self.gromacs_mdrun_nb),
            ("-pme", self.gromacs_mdrun_pme),
            ("-update", self.gromacs_mdrun_update),
            ("-bonded", self.gromacs_mdrun_bonded),
            ("-pin", self.gromacs_mdrun_pin),
        ):
            if value:
                args.extend([flag, value])
        args.extend(str(value) for value in self.gromacs_mdrun_extra_args)
        return args

    # ------------------------------------------------------------------
    # Input / output helpers
    # ------------------------------------------------------------------

    def _write_mdp(self, filepath: str, steps: int, stride: int) -> None:
        """Write a GROMACS MDP run-parameters file.

        If ``mdp_template`` was set in ``prepare()``, the file is read as a
        Python format-string template with the following named replacements:

        ``{steps}``, ``{dt}``, ``{temp}``, ``{stride}``, ``{pressure}``,
        ``{pcoupl}``, ``{tau_p}``, ``{gen_vel}``

        If no template is provided, a built-in default is generated that is
        compatible with spawned walkers (coordinates only, no velocities):

        * NVT   — V-rescale thermostat, ``gen_vel = yes``
        * NPT   — adds Parrinello-Rahman barostat
        """
        pcoupl = "Parrinello-Rahman" if self.npt else "no"
        tau_p = "2.0" if self.npt else "0.0"
        pres_line = (
            (
                f"pcoupltype              = isotropic\n"
                f"tau_p                   = {tau_p}\n"
                f"ref_p                   = {self.pressure:.4f}\n"
                f"compressibility         = 4.5e-5\n"
            )
            if self.npt
            else ""
        )

        if self.mdp_template is not None:
            template_path = Path(self.mdp_template)
            if not template_path.exists():
                raise FileNotFoundError(f"MDP template not found: {self.mdp_template}")
            template = template_path.read_text()
            content = template.format(
                steps=steps,
                dt=self.dt,
                temp=self.temperature,
                stride=stride,
                pressure=self.pressure,
                pcoupl=pcoupl,
                tau_p=tau_p,
                gen_vel="yes",
            )
        else:
            content = (
                f"title                   = Trails-MD MD run\n"
                f"integrator              = md\n"
                f"nsteps                  = {steps}\n"
                f"dt                      = {self.dt:.6f}\n"
                f"\n"
                f"; Output\n"
                f"nstxout                 = 0\n"
                f"nstvout                 = 0\n"
                f"nstfout                 = 0\n"
                f"nstenergy               = {steps}\n"
                f"nstlog                  = {steps}\n"
                f"nstxout-compressed      = {stride}\n"
                f"compressed-x-grps       = System\n"
                f"\n"
                f"; Bond parameters\n"
                f"continuation            = no\n"
                f"constraint_algorithm    = lincs\n"
                f"constraints             = h-bonds\n"
                f"lincs_iter              = 1\n"
                f"lincs_order             = 4\n"
                f"\n"
                f"; Neighbour searching\n"
                f"cutoff-scheme           = Verlet\n"
                f"nstlist                 = 10\n"
                f"rcoulomb                = 1.0\n"
                f"rvdw                    = 1.0\n"
                f"\n"
                f"; Electrostatics\n"
                f"coulombtype             = PME\n"
                f"pme_order               = 4\n"
                f"fourierspacing          = 0.16\n"
                f"\n"
                f"; Temperature coupling\n"
                f"tcoupl                  = V-rescale\n"
                f"tc-grps                 = System\n"
                f"tau_t                   = 0.1\n"
                f"ref_t                   = {self.temperature:.2f}\n"
                f"\n"
                f"; Pressure coupling\n"
                f"pcoupl                  = {pcoupl}\n"
                f"{pres_line}"
                f"\n"
                f"; Periodic boundary conditions\n"
                f"pbc                     = xyz\n"
                f"DispCorr                = EnerPres\n"
                f"\n"
                f"; Velocity generation — always regenerate for spawned frames\n"
                f"gen_vel                 = yes\n"
                f"gen_temp                = {self.temperature:.2f}\n"
                f"gen_seed                = {-1 if self.seed is None else self.seed}\n"
                f"\n"
                f"; Stochastic dynamics seed — pins the V-rescale thermostat's\n"
                f"; random stream so a fixed per-walker seed is bitwise reproducible\n"
                f"; (ld-seed defaults to -1 = random otherwise).\n"
                f"ld-seed                 = {-1 if self.seed is None else self.seed}\n"
            )

        Path(filepath).write_text(content)

    def _write_gro(
        self,
        filepath: str,
        positions_ang: np.ndarray,
        box_ang: np.ndarray | None = None,
    ) -> None:
        """Write a GROMACS GRO file with updated positions.

        Atom and residue metadata are preserved from the original coordinate
        file set by ``prepare()``.  The new positions (in Angstroms) replace
        the stored coordinates.  If *box_ang* is provided the box vectors are
        updated accordingly.

        Parameters
        ----------
        filepath:
            Destination ``.gro`` file path.
        positions_ang:
            Array of shape ``(natoms, 3)`` in **Angstroms** (MDAnalysis native
            units).
        box_ang:
            Array ``[a, b, c, alpha, beta, gamma]`` in Angstroms / degrees, or
            ``None`` to keep the box from the template.
        """
        import MDAnalysis as mda  # type: ignore

        u = mda.Universe(str(self.start_coords_file))
        try:
            u.atoms.positions = positions_ang
            if box_ang is not None:
                u.trajectory.ts.dimensions = np.asarray(box_ang[:6], dtype=np.float32)
            with mda.Writer(filepath, n_atoms=u.atoms.n_atoms) as writer:
                writer.write(u)
        finally:
            u.trajectory.close()

    # ------------------------------------------------------------------
    # Static helpers — position-format conversion
    # ------------------------------------------------------------------

    @staticmethod
    def _split_start_state(start_coords):
        """Split *start_coords* into (positions, box_vectors).

        Mirrors the helper in ``OpenMMEngine`` / ``AmberEngine`` so all three
        engines share the same walker-dict interface.
        """
        if isinstance(start_coords, dict):
            return start_coords.get("positions"), start_coords.get("box_vectors")
        return start_coords, None

    @staticmethod
    def _openmm_positions_to_angstrom(positions) -> np.ndarray:
        """Convert OpenMM Quantity positions (nm) to a numpy array in Angstroms.

        Falls back gracefully when OpenMM is not importable, treating the
        input as a raw array already in nm.
        """
        try:
            from openmm.unit import is_quantity, nanometer  # type: ignore

            if is_quantity(positions):
                pos_nm = positions.value_in_unit(nanometer)
                return (
                    np.array([[v[0], v[1], v[2]] for v in pos_nm], dtype=np.float64)
                    * 10.0
                )
        except ImportError:
            pass
        return (
            np.array([[v[0], v[1], v[2]] for v in positions], dtype=np.float64) * 10.0
        )

    @staticmethod
    def _openmm_box_to_angstrom(box_vectors) -> np.ndarray | None:
        """Convert an OpenMM box-vectors tuple to ``[a, b, c, α, β, γ]`` in
        Angstroms/degrees, handling triclinic cells (see
        :func:`trails_md.engines.base.box_vectors_to_abc_angles`)."""
        try:
            return box_vectors_to_abc_angles(box_vectors)
        except (TypeError, IndexError) as exc:
            logging.warning("GromacsEngine: could not parse box vectors (%s).", exc)
            return None
