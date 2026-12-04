# **SO3LR-SF** - Explainable ML force-field for evaluating protein–ligand binding energy using SO3LR
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![codecov](https://codecov.io/gh/volkamerlab/so3lr-sf/graph/badge.svg?token=A0X4RNCKBI)](https://codecov.io/gh/volkamerlab/so3lr-sf)
[![CI](https://github.com/volkamerlab/so3lr-sf/workflows/CI/badge.svg)](https://github.com/volkamerlab/so3lr-sf/actions)
[![Preprint](https://img.shields.io/badge/preprint-ChemRxiv-critical.svg)](https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15008482/v2)

SO3LR-SF is a comprehensive Python package for calculating protein-ligand interaction energies using SO3LR machine learning force fields. It provides advanced features including structure optimization, explainability analysis, and molecular visualization.

<p align="center">
  <img src="logo/so3lrsf_overview.png" alt="SO3LR-SF overview" width="100%">
</p>

<details>
<summary><h2>🚀 Features</h2><br><sub>Click to show / hide</sub></summary>

### Core Functionality
- **Protein-Ligand Binding Energy Calculation**: Calculate binding energies using SO3LR force fields
- **Protein Trimming**: Trim protein structures around ligands to reduce computational cost
- **Structure Optimization**: Optimize protein, ligand, and complex structures with many ASE optimization algorithms
- **Energy decomposition analysis (EDA)**: Analysis of each energy term individually
- **Ligand Explainability**: Generate per-atom energy contributions and 2D molecular heatmaps for ligands
- **Protein Explainability**: ProLIF-powered interaction fingerprinting with residue-level energy contributions and bond-colored visualizations
- **3D Energy Visualization**: PyMOL-based 3D visualization of protein energy components with side-by-side comparison and energy-based coloring

### File Format Support
- **Protein input**: PDB (preferred for optimization and trimming) and XYZ formats
- **Multi-molecule files**: Automatic splitting of multi-ligand SDF, XYZ or PDB files
- **Outputs**: JSON results, XYZ optimized structures, PNG heatmaps

### Workflow Tracking
- **Silent/Verbose Modes**: Adjustable output verbosity for production deployment and development
- **Comprehensive Error Recovery**: Automatic failure detection and detailed diagnostic reporting
- **Optimization logging**: Complete trajectory logging and convergence analysis for quality assurance

</details>

<details>
<summary><h2>📦 Installation</h2><br><sub>Click to show / hide</sub></summary>

### Prerequisites
- Python 3.12 or 3.13
- [uv](https://docs.astral.sh/uv/) (package & environment manager)

If you don't have `uv` yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Installation Steps

```bash
# Clone the repository
git clone https://github.com/volkamerlab/so3lr-sf.git
cd so3lr-sf

# Create the environment and install all dependencies (including the test group)
uv sync
```

All dependencies are locked in `uv.lock`: JAX 0.10.2, `so3lr` v0.2.0 and the `mlff` fork,
each git dependency pinned to an exact commit. Updating from an older so3lr-sf (JAX 0.5.3)?
Run `uv sync` again to rebuild `.venv`. A local `models/` folder is no longer needed.

**GPU (optional):** `uv sync` installs CPU-only JAX. On a machine with an NVIDIA GPU and
CUDA 12 drivers, add the CUDA plugin afterwards:

```bash
uv pip install "jax[cuda12]==0.10.2"
```

### Activate the Environment

You can either activate the `.venv/` created by `uv sync`:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

`uv sync` also installs the `so3lrsf` command-line tool into the environment.
Once the environment is activated, run commands directly (`pytest`, `so3lrsf ...`).

Alternatively, skip activation and prefix commands with `uv run` (e.g.
`uv run pytest`), which uses the project environment automatically.

### Verify Installation

```bash
# Run tests to verify everything works
uv run pytest

# Or test with a simple calculation
uv run so3lrsf --protein tests/test_data/alanine.xyz --ligands tests/test_data/water.sdf
```

### SO3LR Tauri models

The SO3LR Tauri weights ship inside the pinned upstream `so3lr` package, so no download is
needed. Select a model by name with `--model`:

| `--model` | Resolves to |
|---|---|
| `so3lr-t-s`, `so3lr-t-m`, `so3lr-t-l` | SO3LR-T-S / M / L, 2606 release |
| `so3lr-tauri-{s,m,l}-2606` | the same models, by full name |
| `so3lr-tauri-{s,m,l}-2602` | the published 2602 release |
| `so3lr` | the original SO3LR model |
| `PATH/TO/MODEL` | a checkpoint directory (`hyperparameters.json` plus `params.pkl` or `checkpoints/`), e.g. finetuned |

The 2602 release is the published SO3LR Tauri release and works with `--model so3lr-tauri-{s,m,l}-2602`.
All so3lr-sf benchmark results use the 2606 release, which is what `so3lr-t-s/m/l` and the default point to.

Without `--model`, `so3lrsf` uses upstream's default, `so3lr-tauri-m-2606` (SO3LR-T-M). Earlier
version (v1) defaulted to the original SO3LR model; use `--model so3lr` to reproduce those results.
The Tauri weights are licensed CC BY-NC 4.0 (non-commercial use only); see the [so3lr NOTICES](https://github.com/general-molecular-simulations/so3lr/blob/main/NOTICES.md).

```bash
uv run so3lrsf --protein protein.pdb --ligands ligand.sdf --model so3lr-t-m
```

See `benchmarks/README.md` for how `--model` is used across the benchmark suite.

### Docker Installation

For containerized deployment, you can either pull the pre-built image or build from source:

#### Option 1: Pull Pre-built Image
```bash
# Pull the pinned image
docker pull hamzaibrahim21/so3lr-sf:v2.0.0

# Run container
docker run --rm -it hamzaibrahim21/so3lr-sf:v2.0.0

# For GPU support (requires NVIDIA Container Toolkit)
docker run --gpus all --rm -it hamzaibrahim21/so3lr-sf:v2.0.0
```

#### Option 2: Build from Source
```bash
# Build the Docker image
docker build -f Docker/Dockerfile -t so3lr-sf:v2.0.0 .

# Run the test suite (tests/ is not baked into the image; bind-mount the repo)
docker run --rm -v "$PWD:/src" -w /src \
  --entrypoint /app/.venv/bin/python so3lr-sf:v2.0.0 -m pytest tests/ --verbose
```

</details>

<details>
<summary><h2>🏗️ Architecture</h2><br><sub>Click to show / hide</sub></summary>

### Module Organization
```
src/
├── calculator.py                      # SO3LR calculator implementation
├── interaction_energy.py              # Main energy calculation functions
├── optimization.py                    # Constrained structure optimization of the protein-ligand complex
├── constraint.py                      # Handle optimization constraints either by-atom or by-residue
├── trim.py                            # Trim protein around ligand: by-residue (PDB, with gap bridging + H-capping) or by-atom (XYZ)
├── explainability.py                  # Energy-based explainability analysis and visualization
├── explain_utils.py                   # Utility functions for explainability analysis
├── molecule_loader.py                 # Molecule loading and file format handling
├── utils.py                           # General utility functions and I/O operations
├── visualizer.py                      # 3D Protein-Ligand Energy Visualizer for PyMOL
└── __init__.py                        # Package interface
```
### Full pipeline output directory structure
```
results_steps_{#_steps}_fmax{FMAX}/
├── individual_ligands/                     # Extracted ligands (for multi-SDF)
│   └── ligand_001.sdf
├── ligand_exp/                             # Explainability heatmaps
│   └── ligand_001_heatmap.png
├── pl_2d_exp/                              # 2D protein-ligand interaction heatmaps
│   └── ligand_001_protein_interaction.png
├── pl_3d_exp/                              # 3D protein-ligand interaction heatmaps
│   ├── complex_ligand_001_constrained_opt.pdb
│   └── ligand_001_3d_visualization.pml
├── constrained_opt_complexes/              # Optimized protein-ligand complexes
│   └── ligand_001_complex_constrained_opt.xyz
├── constrained_opt_components/             # Extracted optimized protein and ligand components
│   ├── {protein_name}_ligand_001_constrained_opt.xyz
│   └── ligand_001_constrained_opt.xyz
├── results_summary.json                    # Main results file
└── optimization_log.json                   # Optimization details
```

</details>


<details>
<summary><h2>📋 Command Line Interface</h2><br><sub>Click to show / hide</sub></summary>

### Simple example

The core command takes a protein and one or more ligands and prints the
protein-ligand interaction energy:

```bash
so3lrsf --protein protein.pdb --ligands ligand.sdf
```
Every other flag below is optional and layers extra steps (trimming,
optimization, explainability) on top of this basic call.

### Required Arguments
- `--protein`: Path to protein structure file
- `--ligands`: Path to ligand file, directory, or multi-SDF file

### Workflow Options
- `--trim FLOAT`: Trim protein around ligand(s) with specified radius in Angstroms
- `--optimize FLOAT`: Optimize structures with constrained radius around ligand (default: 4.0 Å)
- `--exp-lig`: Generate explainability analysis and heatmaps
- `--exp-prot`: Generate protein explainability with protein-ligand interaction analysis and interacting residue coloring depending on their energy contribution
- `--exp-3d`: Generate 3D PyMOL visualization of protein energy components

### Trimming Parameters
- `--trim-lig FILE`: Specific ligand file to use for trimming

For **PDB** input, trimming keeps complete residues, bridges short sequence gaps
(up to 2 missing residues) between selected residues to preserve local chain
continuity, and caps every backbone/side-chain valence severed at a truncation
boundary with a single hydrogen. For **XYZ** input only individual atoms within
the radius are kept (no residue completeness, gap bridging, or capping) and a
warning is emitted — use PDB input for the full protocol.

### Optimization Parameters
- `--optimize FLOAT`: Enable optimization with specified radius around ligand in Angstroms (default: 4.0 if no value provided)
- `--optimizer {FIRE,FIRE2,LBFGS,BFGS,BFGSLineSearch,LBFGSLineSearch,GPMin,MDMin,ODE12r,GoodOldQuasiNewton,QuasiNewton}`: Optimization algorithm (default: FIRE)
- `--fmax FLOAT`: Force convergence criterion in eV/Å (default: 0.05)
- `--steps INT`: Maximum optimization steps (default: 100)

### Model Parameters
- `--elec-lr-cutoff FLOAT`: Long-range cutoff (Angstroms) for the electrostatic term (default: 10.0).
  Dispersion and the long-range neighbour list are pinned to 1000 Å. Recommended: **10** for
  ranking / relative potency, **1000** for absolute interaction energies compared to DFT.
- `--model NAME|PATH`: `so3lr-t-s/m/l`, an upstream model name, or a checkpoint directory
  (default: `so3lr-t-m`; see "SO3LR Tauri models" above).
- `--dp`: Enable double precision (float64) for JAX-MD powered calculations

### Charge Parameters
- `--charge-lig INT`: Charge of the ligand (default: 0)
- `--charge-prot INT`: Charge of the protein (default: 0)
- `--charge-cpx INT`: Charge of the complex (default: 0)

### Logging & Output
- `-v, --verbose`: Enable detailed logging output (INFO level)
- `--debug`: Enable debug level logging (includes verbose output and detailed debugging information)
- `--opt-log`: Save optimization details to JSON file

</details>


<details>
<summary><h2>🔧 Quick Start</h2><br><sub>Click to show / hide</sub></summary>

### Basic Usage

```bash
# Simple protein-ligand interaction calculation
so3lrsf --protein protein.pdb --ligands ligand.sdf

# With structure optimization
so3lrsf --protein protein.pdb --ligands ligand.sdf --optimize 4.0

# With trimming, constrained optimization and 2D explainable ligand energies
so3lrsf --protein protein.pdb --ligands ligands.sdf \
  --trim 10.0 --optimize 4.0 --exp-lig --verbose
```

### Python API

```python
from src import So3lrSfCalculator, protein_ligand_interaction

# Initialize calculator
calc = So3lrSfCalculator()

# Simple interaction energy
interaction_energy = protein_ligand_interaction(
    "protein.pdb", "ligand.sdf", calc
)
print(f"Interaction energy: {interaction_energy:.3f} eV")

# With explainability analysis
interaction_energy, analysis = protein_ligand_interaction(
    "protein.pdb", "ligand.sdf", calc,
    explainability=True,
    heatmap_output="heatmap.png"
)
print(f"Binding energy: {interaction_energy * 23.06:.1f} kcal/mol")
print(f"Component contributions: {analysis['component_totals']}")
```

</details>


<details>
<summary><h2>💡 Examples</h2><br><sub>Click to show / hide</sub></summary>

### Example 1: Basic Calculation
```bash
so3lrsf \
    --protein tests/test_data/alanine.xyz \
    --ligands tests/test_data/water.sdf
```

### Example 2: Multi-Ligand Screening + Trim the protein
```bash
so3lrsf \
    --protein target.pdb \
    --ligands ligand_library.sdf \
    --trim 10.0 \
    --trim-lig ref_lig.sdf \
    --verbose
```

### Example 3: Constrained Optimization (Default)
```bash
so3lrsf \
    --protein protein.pdb \
    --ligands ligands.sdf \
    --optimize 4.0 \
    --optimizer FIRE \
    --fmax 0.05 \
    --steps 100 \
    --verbose
```

### Example 4: Full Analysis Pipeline
```bash
so3lrsf \
    --protein protein.pdb \
    --ligands multi_ligands.sdf \
    --trim 8.0 \
    --optimize 4.0 \
    --exp-lig \
    --opt-log \
    --verbose
```

### Example 5: Protein-Ligand Interaction Analysis
```bash
so3lrsf \
    --protein protein.pdb \
    --ligands ligand.sdf \
    --exp-prot \
    --verbose
```

### Example 6: With Explicit Charge Parameters
```bash
so3lrsf \
    --protein protein.pdb \
    --ligands ligand.sdf \
    --charge-prot -2 \
    --charge-lig 1 \
    --charge-cpx -1 \
    --optimize 4.0 \
    --verbose
```

### Example 7: Debug Mode for Troubleshooting
```bash
so3lrsf \
    --protein protein.pdb \
    --ligands ligand.sdf \
    --debug \
    --optimize 4.0
```

</details>

<details>
<summary><h2>📊 Output Files</h2><br><sub>Click to show / hide</sub></summary>

### Results Summary example (`results_summary.json`)
```json
{
  "workflow_parameters": {
    "protein": "path/to/protein.xyz",
    "ligands_source": "path/to/ligand.xyz",
    "trim": null,
    "trim_radius": null,
    "optimize": 3.0,
    "opt_radius": 3.0,
    "ligand explain 2D": false,
    "PL interactions explain 2D": false,
    "PL interactions explain 3D": false,
    "optimizer": "FIRE",
    "fmax": 0.05,
    "steps": 100
  },
  "summary": {
    "total_ligands": 1,
    "successful": 1,
    "failed": 0
  },
  "results": [
    {
      "ligand_name": "ligand",
      "ligand_file": "path/to/ligand.xyz",
      "interaction_energy": -2.7811279296875,
      "binding_energy_kcal_mol": -64.13281005859375,
      "ligand_explainability": {
        "protein_energy_components": {
          "electrostatic_energy": -13.823354721069336,
          "repulsion": 36.19248580932617,
          "dispersion_energy": -6.992919445037842,
          "nn_energy": -679.03564453125
        },
        "ligand_energy_components": {
          "electrostatic_energy": -1.2963955402374268,
          "repulsion": 2.4064440727233887,
          "dispersion_energy": -0.5644962787628174,
          "nn_energy": -60.04219436645508
        },
        "complex_energy_components": {
          "electrostatic_energy": -14.730865478515625,
          "repulsion": 38.59886932373047,
          "dispersion_energy": -9.317378997802734,
          "nn_energy": -740.4879150390625
        },
        "interaction_energy_components": {
          "electrostatic_energy": 0.3888847827911377,
          "repulsion": -6.0558319091796875e-05,
          "dispersion_energy": -1.7599632740020752,
          "nn_energy": -1.4100761413574219
        }
      }
    }
  ]
}
```

</details>


<details>
<summary><h2>🤝 Contributing</h2><br><sub>Click to show / hide</sub></summary>

We welcome contributions! Please see our CONTRIBUTING.md (to be written) for details on:
- Code style and formatting
- Testing requirements
- Documentation standards
- Pull request process

</details>

## 📚 Citation

If you use SO3LR-SF in your work, please cite the preprint:

> Hamza Agha, Sergio Suárez-Dou, Adil Kabylda, Alexandre Tkatchenko, Andrea Volkamer.
> *Explainable ML force-field for evaluating protein–ligand binding energy using SO3LR*.
> ChemRxiv (2026). https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15008482/v2

```bibtex
@article{so3lrsf2026agha,
  author  = {Hamza Agha and Sergio Su{\'a}rez-Dou and Adil Kabylda and Alexandre Tkatchenko and Andrea Volkamer},
  title   = {Explainable ML force-field for evaluating protein--ligand binding energy using SO3LR},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15008482/v2},
  url     = {https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15008482/v2},
  note    = {Preprint}
}
```

Please also cite the SO3LR paper for the model you use.

SO3LR Tauri:

```bibtex
@article{kabylda2026so3lrtauri,
  author  = {Kabylda, Adil and Br{\"u}nig, Florian N. and Gallegos, Miguel and Frank, J. Thorben and Moerman, Evgeny and Unke, Oliver T. and Chmiela, Stefan and M{\"u}ller, Klaus-Robert and Tkatchenko, Alexandre},
  title   = {{SO3LR Tauri}: Generally Applicable Force Fields for Reactive (Bio)Molecular Simulations Covering the Periodic Table},
  journal = {arXiv preprint arXiv:2611.06237},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.06237}
}
```

SO3LR:

```bibtex
@article{kabylda2025so3lr,
  author  = {Kabylda, Adil and Frank, J. Thorben and Su{\'a}rez-Dou, Sergio and Khabibrakhmanov, Almaz and Medrano Sandonas, Leonardo and Unke, Oliver T. and Chmiela, Stefan and M{\"u}ller, Klaus-Robert and Tkatchenko, Alexandre},
  title   = {Molecular Simulations with a Pretrained Neural Network and Universal Pairwise Force Fields},
  journal = {Journal of the American Chemical Society},
  volume  = {147},
  number  = {37},
  pages   = {33723},
  year    = {2025},
  doi     = {10.1021/jacs.5c09558}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

The SO3LR Tauri model weights (including the default model) are licensed separately under
CC BY-NC 4.0, which does not permit commercial use; the original SO3LR weights are MIT.
See the [NOTICES](https://github.com/general-molecular-simulations/so3lr/blob/main/NOTICES.md) in `so3lr` repository.
