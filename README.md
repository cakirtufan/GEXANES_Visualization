# GEXANES Visual Analyzer

A small Python/Tkinter tool for visualizing GEXANES / grazing-exit XANES scan folders. It reads pnCCD `.h5` files, builds angular intensity profiles, applies NMF to separate layer/component information, and can fit Gaussian Process Regression (GPR) separately to each NMF layer spectrum for BO-informed scans.

This README describes how to install, run, and use the analyzer.

---

## 1. What is included?

```text
GEXANES_Visual_(bayes_standard).py   Core analysis functions
gexanes_visual_ui.py                 Small Tkinter user interface
gexanes_layer_gpr_patch.diff         Patch showing the NMF-layer-wise GPR correction
test_plot.png                        Example output from a synthetic test run
README.md                            This documentation
```

Keep `gexanes_visual_ui.py` and `GEXANES_Visual_(bayes_standard).py` in the same folder. The UI dynamically loads the analysis script from the same directory.

---

## 2. Main idea of the workflow

The analyzer performs the following steps:

```text
.h5 scan files
    -> read Raw detector data
    -> select detector channel window, e.g. 195:215
    -> sum selected channels
    -> build angular profile for each energy point
    -> create Energy x Angle matrix
    -> apply NMF
    -> plot layer spectra and angular profiles
    -> optionally fit GPR to each NMF layer spectrum
```

The resulting data matrix has the approximate shape:

```text
number of energy points x 264 angular pixels
```

The NMF decomposition separates this matrix into:

```text
W matrix: energy-dependent layer/component spectra
H matrix: angular layer/component profiles
```

For two components, the plotting convention is:

```text
component 0 -> Layer 2
component 1 -> Layer 1
```

This convention is kept from the earlier analysis script. However, the physical layer assignment should always be checked from the angular `H` profiles.

---

## 3. Important BO-informed correction

In the corrected version, BO-informed GPR is **not** fitted to the scalar Bayesian optimizer target.

The old behavior was conceptually:

```text
BO log energy + BO target -> one GPR mean curve
```

The corrected behavior is:

```text
scan data -> NMF -> W[:, 0], W[:, 1], ... -> one GPR per NMF layer/component
```

This is important because the BO target is only the scalar objective used during acquisition. For the final GEXANES interpretation, the layer-resolved spectra come from the NMF `W` matrix. Therefore, the GPR smoothing/interpolation must be applied separately to each layer spectrum.

---

## 4. Installation

### Recommended Python packages

Install the required packages with:

```bash
pip install numpy pandas h5py matplotlib scikit-learn
```

The UI uses Tkinter. On most Windows Python installations, Tkinter is already included.

On Linux, you may need:

```bash
sudo apt install python3-tk
```

### Optional: use a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

Then install the packages:

```bash
pip install numpy pandas h5py matplotlib scikit-learn
```

---

## 5. Quick start with the UI

From the folder containing the scripts, run:

```bash
python gexanes_visual_ui.py
```

Then:

1. Click **Browse...** and select the folder containing the `.h5` scan files.
2. Set the detector channel window.
3. Set the energy range or select a BO log file.
4. Select the experiment mode: `Standard` or `BO-informed`.
5. Select the number of NMF components, usually `2` for a two-layer sample.
6. Click **Run analysis**.
7. Use **Save plot...** to export the current figure.

---

## 6. UI controls

### Data folder

Folder containing the pnCCD `.h5` files. The analyzer searches recursively for files ending in `.h5`.

The files are sorted by the scan number at the end of the filename. For example:

```text
scan_001.h5
scan_002.h5
scan_003.h5
```

or:

```text
RUB_standardscan_less_149.h5
RUB_standardscan_less_150.h5
```

### Detector channels

The detector channel window used to select the fluorescence line.

Example for the Cr K-alpha region used in the original workflow:

```text
Min = 195
Max = 215
```

The selected range is used as:

```python
data[:, :, chan_min:chan_max]
```

So `195:215` means channel 195 is included and channel 215 is excluded.

### Energy axis

Used for `Standard` scans.

Example:

```text
Min eV = 5980
Max eV = 6040
```

If the number of files exactly matches the integer energy range, the analyzer uses a 1 eV step. Otherwise, it creates a linearly spaced axis between the selected minimum and maximum.

### Experiment mode

There are two modes:

```text
Standard
BO-informed
```

Use `Standard` for normal energy scans where the energy axis can be generated from the selected min/max values.

Use `BO-informed` for Bayesian optimization / BO-guided scans where the measured energies are stored in a JSON-lines BO log.

### BO log JSON

Only required for `BO-informed` mode.

Expected minimal line format:

```json
{"target": 123.4, "params": {"x": 6025.0}}
```

The analyzer uses the energy value in `params`, not the scalar `target`, for the layer-wise GPR.

If an energy value is below `100`, the analyzer assumes it is in keV and multiplies it by `1000` to convert it to eV.

### NMF components

Number of components/layers to extract.

Typical settings:

```text
2 components -> two-layer sample
1 component  -> single dominant layer/spectrum
3+ components -> exploratory decomposition
```

For most of the current GEXANES layer analysis, `2` is the expected choice.

---

## 7. Standard scan usage

Use this when the `.h5` files belong to a normal energy scan.

### Step-by-step

1. Start the UI:

   ```bash
   python gexanes_visual_ui.py
   ```

2. Select the scan folder with **Browse...**.

3. Set the channel window, for example:

   ```text
   Min = 195
   Max = 215
   ```

4. Set the energy range, for example:

   ```text
   Min eV = 5980
   Max eV = 6040
   ```

5. Select:

   ```text
   Experiment = Standard
   ```

6. Enable NMF and set:

   ```text
   Components = 2
   ```

7. Click **Run analysis**.

8. Check the plots:

   - last scan detector image/profile,
   - angular profiles across the scan,
   - NMF `W` layer spectra,
   - NMF `H` angular profiles.

9. Save the figure with **Save plot...**.

---

## 8. BO-informed scan usage

Use this when the scan folder comes from a BO-guided acquisition and the measured energies are stored in a BO log.

### Step-by-step

1. Start the UI:

   ```bash
   python gexanes_visual_ui.py
   ```

2. Select the scan folder containing the `.h5` files.

3. Select:

   ```text
   Experiment = BO-informed
   ```

4. Select the BO JSON log using **Browse log...**.

5. Set the channel window, for example:

   ```text
   Min = 195
   Max = 215
   ```

6. Enable NMF and set:

   ```text
   Components = 2
   ```

7. Click **Run analysis**.

8. The analyzer will:

   ```text
   read BO energies
   -> align them with the sorted h5 files
   -> build the Energy x Angle matrix
   -> run NMF
   -> fit one GPR per NMF layer/component
   -> plot layer-wise GPR means and confidence intervals
   ```

### Important alignment rule

The number of BO log energy entries must match the number of `.h5` files in the selected folder.

If they do not match, the analyzer stops with an error because it cannot safely align files and energies.

---

## 9. Output plots

The summary figure contains several panels.

### 1. Last scan image/profile

Shows the last detector image after channel selection and its angular intensity profile.

### 2. Angular profiles across the scan

Shows representative angular profiles at different energy points.

### 3. NMF W matrix

Shows the layer/component spectra as a function of energy.

This is the most important plot for layer-resolved XANES interpretation.

### 4. NMF H matrix

Shows the angular profile of each NMF component.

Use this plot to decide which component corresponds to surface, oxide, bulk, or deeper layer contribution.

### 5. Layer-wise GPR plots

Only shown in `BO-informed` mode.

Each NMF component gets its own GPR fit:

```text
Layer 2 / component 0 -> own GPR mean + confidence interval
Layer 1 / component 1 -> own GPR mean + confidence interval
```

---

## 10. Programmatic usage without UI

You can also use the analyzer directly from Python.

```python
from pathlib import Path
import importlib.util

analysis_file = Path("GEXANES_Visual_(bayes_standard).py")
spec = importlib.util.spec_from_file_location("gexanes_visual_analysis", analysis_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

analysis = module.analyze_scan(
    scan_directory="path/to/h5/folder",
    chan_min=195,
    chan_max=215,
    energy_min=5980,
    energy_max=6040,
    bo_log_file=None,  # use "path/to/log_bae_opt.json" for BO-informed scans
)

fig = module.plot_analysis_summary(
    analysis,
    include_nmf=True,
    nmf_components=2,
    use_gpr=False,  # set True for BO-informed layer-wise GPR plots
)

fig.savefig("gexanes_summary.png", dpi=200)
```

For BO-informed usage:

```python
analysis = module.analyze_scan(
    scan_directory="path/to/bo/h5/folder",
    chan_min=195,
    chan_max=215,
    energy_min=5980,
    energy_max=6040,
    bo_log_file="path/to/log_bae_opt.json",
)

fig = module.plot_analysis_summary(
    analysis,
    include_nmf=True,
    nmf_components=2,
    use_gpr=True,
)

fig.savefig("gexanes_bo_layer_gpr_summary.png", dpi=200)
```

---

## 11. Expected input data

### HDF5 files

Each `.h5` file is expected to contain a dataset named:

```text
Raw
```

The original workflow assumes pnCCD-like detector data compatible with:

```text
x pixels x y pixels x energy channels
```

The current analysis uses the channel dimension like this:

```python
raw_data[:, :, chan_min:chan_max]
```

### BO log file

The BO log must be JSON-lines format, meaning one JSON object per line.

Example:

```json
{"target": 0.123, "params": {"x": 5980.0}}
{"target": 0.456, "params": {"x": 6030.0}}
{"target": 0.321, "params": {"x": 6010.0}}
```

The scalar `target` is kept for compatibility with previous BO logs, but the corrected analyzer does not use it for final layer-wise GPR fitting.

---

## 12. Troubleshooting

### No `.h5` files found

Check that the selected folder contains `.h5` files. The analyzer searches recursively, but the files must end with `.h5`.

### The `Raw` dataset is missing

The analyzer expects each file to contain:

```text
Raw
```

If your files use another dataset name, update `open_read_data()` in `GEXANES_Visual_(bayes_standard).py`.

### BO log has a different number of entries than the `.h5` folder

The analyzer requires one BO energy entry per `.h5` file. Check for:

- incomplete scans,
- repeated files,
- extra test files in the folder,
- wrong BO log selected,
- file sorting mismatch.

### NMF fails

Try:

- reducing the number of components,
- checking the selected channel window,
- removing corrupted or empty scan files,
- checking that the data are non-negative,
- comparing the raw angular profiles before running NMF.

### Layer assignment looks swapped

This can happen because NMF component order is mathematical, not physical.

Check the NMF `H` angular profiles and assign the physical layer labels based on the expected emission-angle behavior.

### GPR plot looks strange

Check:

- whether the BO log belongs to the selected scan folder,
- whether the file order matches the acquisition order,
- whether the NMF `W` spectra look reasonable before GPR,
- whether the selected channel window corresponds to the correct emission line.

---

## 13. Current limitations

- The detector angular axis is currently hard-coded as `0` to `1.47` degrees with `264` pixels.
- The analyzer assumes the data are stored in the `Raw` dataset.
- BO-informed mode assumes that sorted `.h5` file order corresponds to the BO log order.
- NMF layer labels are conventional and must be physically verified.
- The UI is designed as a compact helper tool, not a full data-reduction pipeline.

---

## 14. Recommended practical workflow

For a real analysis session, use this order:

```text
1. Run Standard or BO-informed analysis with NMF = 2.
2. Inspect angular profiles.
3. Inspect NMF H matrix to identify layer order.
4. Inspect NMF W spectra.
5. For BO-informed data, inspect layer-wise GPR plots.
6. Save the summary plot.
7. Use exported results/plots for comparison with standard scan or reference spectra.
```

For publication-quality results, always verify the NMF component assignment and compare with the corresponding standard scan or reference spectra.
