# Gap opening by giant planets in a 3D SPH disk (AMUSE)

AMUSE simulations of gap opening by giant planets in a 3D gas disk:

| Script | What it does |
|---|---|
| `scripts/gap.py` | One Jupiter-mass planet (5.2 au) in a 3D disk. Reproduces the gap depth, the gap shape and the meridional flow. |
| `scripts/gap_res.py` | Jupiter + a Saturn-mass planet locked in a 3:2 mean-motion resonance, in the same disk. |

Both scripts couple Huayno (star + planets, N-body) and Fi (gas, SPH) with the AMUSE `Bridge`.
The gas feels the star and the planets; the planets do not feel the gas (no migration).
Simulation and figures are made by the same script: there are no other scripts to run.

## 1. Installation

You need Python >= 3.8, a C/C++/Fortran compiler, an MPI library, GSL, FFTW and HDF5
(see the [AMUSE installation guide](https://amuse.readthedocs.io/en/latest/install/index.html)).
On Ubuntu:

```bash
sudo apt-get install build-essential gfortran python3-dev python3-venv mpich libmpich-dev \
    libgsl-dev cmake libfftw3-dev libgmp3-dev libmpfr-dev libhdf5-serial-dev hdf5-tools
```

Then, in a virtual environment:

```bash
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip wheel
pip install -r requirements.txt
```

`requirements.txt` installs only the AMUSE framework and the two codes that are used (Fi and Huayno).
If the install fails, follow the AMUSE guide for your system: the exact package names can change between versions.

## 2. Quick test (a few minutes on a laptop)

```bash
python scripts/gap.py --quick
python scripts/gap_res.py --quick
```

`--quick` uses 20 000 gas particles and 25 yr (about 2 planet orbits). It checks that the installation and the whole
pipeline (simulation, checkpoint, figures) work. **The gap does not open in this time, and the resolution is too low
for science.** Output goes to `runs/gap_quick/` and `runs/gap_res_quick/`.

## 3. Production runs

```bash
python scripts/gap.py     --run-dir runs/gap     --ngas 100000 --t-end-yr 10000
python scripts/gap_res.py --run-dir runs/gap_res --ngas 100000 --t-end-yr 10000
```

Run the two scripts in any order; they are independent. Gas parallelisation uses OpenMP, so set the number of
threads first, e.g. `export OMP_NUM_THREADS=8`.

Useful options (`--help` lists all of them):

| Option | Meaning |
|---|---|
| `--run-dir` | Output directory. |
| `--ngas` | Number of SPH particles. |
| `--t-end-yr` | End time [yr]. |
| `--wall-budget-s` | Save a checkpoint and exit after this many seconds. |
| `--plots-only` | Do not simulate: remake the figures from the checkpoint. |
| `--ecc-jupiter`, `--ecc-saturn`, `--sat-phase-deg` | Initial orbits (`gap_res.py` only). |

### Restarting and long runs

Every execution restarts automatically from the last checkpoint in `--run-dir`. To split a long run over several
executions (any batch system, or a plain shell loop), run the same command again, with a wall-time limit:

```bash
until [ -f runs/gap/DONE ]; do python scripts/gap.py --run-dir runs/gap --wall-budget-s 3600; done
```

`--ngas` must be the same at every restart. The file `DONE` appears when `--t-end-yr` is reached.
On a cluster, put the same command in your own job script; nothing in the code depends on the scheduler.

## 4. Output

```
<run-dir>/
    params.json     parameters of the run
    plots/          sigma maps, gap depth, radial profiles, meridional flow, diagnostics
    snapshots/      gas positions (.npz) every 200 yr
    checkpoint/     restart files and diagnostics time series
    DONE            written when the run is finished
```

To regenerate the figures without re-running, use `python scripts/gap.py --run-dir runs/gap --plots-only`.

## 5. Citing

If you use this code, please cite AMUSE (Portegies Zwart et al. 2009; Pelupessy et al. 2013) and the codes Fi and Huayno.

## 6. License

MIT, see `LICENSE`.
