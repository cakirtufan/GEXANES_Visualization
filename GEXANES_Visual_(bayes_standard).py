# -*- coding: utf-8 -*-
"""
Created on Tue Nov 22 15:07:53 2022

@author: ccakir
"""
import time, os, pickle, warnings, json 
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import h5py
from pathlib import Path
from sklearn.decomposition import NMF
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern , ConstantKernel
from sklearn.gaussian_process.kernels import ConstantKernel, WhiteKernel, Matern
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import SparsePCA
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.exceptions import ConvergenceWarning
from mpl_toolkits.mplot3d import Axes3D




raw_data=[]
data_surface=[]
data_bulk=[]
spec=[]

# 
# directory="D:\\RUB_standartscan_30sec\\"
# directory="I:\\MEA_working\\standard\\"
# directory="H:\\crconi_last_20min\\"
directory ="M:\\experiment\\bayes_very_last\\standart_scan\\"
# directory ="D:\\bayes_very_last\\bayes_1min_2\\"
# directory ="D:\\std_1min\\"
# directory = "D:\\manuel\\mak55m_fe_long\\" 
# dir_bayes = "D:\\bayes_very_last\\bayes_1min_2\\23.09.2022_17_16_54_log_bae_opt.json"
# dir_bayes = 


def find_files(directory):

    
    ##### find files in directory ends with .h5
    ##### directory is location of folder 
    
    file_names=[]
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".h5"):
                file_names.append(os.path.join(root, file))
                
    return file_names


def _scan_number(file_name):
    stem = Path(file_name).stem
    try:
        return int(stem.split("_")[-1])
    except ValueError:
        return stem


def sort_scan_files(file_names):
    return sorted(file_names, key=_scan_number)

def spectrum_file_for_h5(file_name):
    file_path = Path(file_name)
    return file_path.with_name(f"{file_path.stem}_spectrum.txt")


def read_xrf_spectrum(spectrum_file):
    spectrum = pd.read_csv(
        spectrum_file,
        comment="#",
        sep=r"\s+",
        names=["channel", "energy", "intensity", "maximum"],
        engine="python",
    )
    spectrum = spectrum.dropna()
    if spectrum.empty:
        raise ValueError(f"No spectrum data found in {spectrum_file}")
    return spectrum


def read_last_xrf_spectrum(scan_directory):
    file_names = sort_scan_files(find_files(scan_directory))
    if not file_names:
        raise FileNotFoundError("No .h5 files were found in the selected directory.")

    last_h5 = file_names[-1]
    spectrum_file = spectrum_file_for_h5(last_h5)
    if not spectrum_file.exists():
        raise FileNotFoundError(
            f"Expected matching spectrum file next to the last h5 file:\n{spectrum_file}"
        )

    return {
        "h5_file": last_h5,
        "spectrum_file": str(spectrum_file),
        "spectrum": read_xrf_spectrum(spectrum_file),
    }

def open_read_data(file_name):
    
    
    with h5py.File (file_name,'r') as hf:
        
        np_raw_data =np.array(hf.get('Raw'))      

    return np_raw_data

def create_dataframe(data, px_r, ene_r, energy):     
    
    fin_data=np.asarray(data).reshape(ene_r, px_r)
    df=pd.DataFrame(fin_data)
    df["energy"]=energy
    df_sort=df.sort_values("energy")
    df_sort=df_sort.drop(columns = ["energy"])
    
    return df_sort

def get_df_rows(dataframe):

    zata=[]
    for index, row in dataframe.iterrows():
        zata.append(row)
        
    return zata
        
def get_layer_region(data, range1, range2):
    
    zita=[]
    for i in data:
        zita.append(np.sum(i[range1:range2]))
        
    return zita

    
def gaussian_regression(x_axis, y_axis, min_ene, max_ene, step):
    
    xgrid=np.linspace(min_ene,max_ene,step)
    x_values = np.asarray(x_axis, dtype=float)
    y_values = np.asarray(y_axis, dtype=float).ravel()
    sort_index = np.argsort(x_values)
    x_values = x_values[sort_index]
    y_values = y_values[sort_index]

    kernel = ConstantKernel(1) * (Matern(nu=1.5)+WhiteKernel(noise_level=0.01))
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, normalize_y=True)
    gp.set_params(alpha=1e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(x_values.reshape(-1,1), y_values)
    y_pred, sigma = gp.predict(np.array(xgrid).reshape(-1,1), return_std=True)
    
    return y_pred, sigma, xgrid


def split_nmf_res_H(H):
    

    return [x for x in H]
        
def split_nmf_res_w(W):
     
    return list(map(list, zip(*W)))    
    
       
def nmf_(data, alpha_W, alpha_H, n_components=2):
    n_components = int(n_components)
    if n_components < 1:
        raise ValueError("NMF component count must be at least 1.")

    max_components = min(np.asarray(data).shape)
    if n_components > max_components:
        raise ValueError(
            f"NMF component count cannot be greater than {max_components} "
            f"for data shape {np.asarray(data).shape}."
        )
        
    model = NMF(
        n_components=n_components,
        init='random',
        random_state=0,
        alpha_W=alpha_W,
        alpha_H=alpha_H,
        max_iter=10000,
        verbose=0,
        tol=8e-4,
        solver="cd",
    )
    
    W = model.fit_transform(data)
    H = model.components_    
    

    
    return np.asarray(split_nmf_res_H(H)).T, np.asarray(split_nmf_res_w(W)).T



def plot():
    
    angle=np.linspace(0,1.47,264)

    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()
    fig3, ax3 =  plt.subplots(subplot_kw={"projection": "3d"})
    fig4, ax4 = plt.subplots()
    fig5, ax5 = plt.subplots()
    fig6, ax6 = plt.subplots()
    fig7, ax7 = plt.subplots()
    
    """Plot Ang Int_alone"""
    
    # ax1=fig.add_subplot(231)
    
    ax1.imshow(np.sum(region[-1], axis=2), extent=[0,1.47,0,max(np.sum(np.sum(region[-1], axis=2), axis=0))], aspect="auto")
    ax1.plot(angle, np.sum(np.sum(region[-1], axis=2), axis=0), color="#FF6600", linewidth=5, label="6025 eV")
    # ax1.vlines(x=0.8, ymin=0, ymax= 5800, clip_on= True, color = '#FD9191', linewidth=4, label="Surface 0.8°", linestyle='dashed')
    # ax1.vlines(x=0.9, ymin=0, ymax= 5800, clip_on= True, color = '#6E0202', linewidth=4, label="Bulk > 0.9°", linestyle='dashed')
    ax1.grid(True)
    ax1.set_ylabel("Intensity (a.u.)", fontsize=50)
    ax1.set_xlabel("Emission Angle (°)", fontsize=50)
    ax1.tick_params(axis="x", labelsize=50)
    ax1.tick_params(axis="y", labelsize=50)
    ax1.legend( prop={"size":50})
    
    
    """Plot Multiple Ang_int_ """
    
    # ax2=fig.add_subplot(232)
    
    for i in range(0,len(region),10):
        
        ax2.plot(angle, np.sum(np.sum(region[i], axis=2), axis=0), linewidth=5, label=str(5975+i)+ " " + "eV")
    
    ax2.plot(angle, np.sum(np.sum(region[-1], axis=2), axis=0), linewidth=5, label=str(6025)+ " " + "eV")
    
    ax2.vlines(x=0.78, ymin=0, ymax= 5800, clip_on= True, color = '#FD9191', linewidth=4, linestyle='dashed')
    ax2.vlines(x=0.9, ymin=0, ymax= 5800, clip_on= True, color = '#6E0202', linewidth=4, linestyle='dashed')
    ax2.grid(True)
    ax2.set_ylabel("Intensity (a.u.)", fontsize=50)
    ax2.set_xlabel("Emission Angle (°)", fontsize=50)
    ax2.tick_params(axis="x", labelsize=50)
    ax2.tick_params(axis="y", labelsize=50)
    ax2.legend( prop={"size":50})
    
    
    
    H_comp, W_comp = nmf_(df, alpha_H=0.1, alpha_W=0)  
    
    # ax4 = fig.add_subplot(224)
    
    
    ax4.plot(energy, W_comp[:,0], linewidth=5, label= "Layer 2", color="#0000CC")
    ax4.plot(energy, W_comp[:,1], linewidth=5, label= "Layer 1", color="#800000")
    ax4.grid(True)
    ax4.set_ylabel("Intensity (a.u.)", fontsize=50)
    ax4.set_xlabel("Energy (eV)", fontsize=50)
    ax4.tick_params(axis="x", labelsize=50)
    ax4.tick_params(axis="y", labelsize=50)
    ax4.legend( prop={"size":50})
    
    
    # ax5 = fig.add_subplot(225)
    
    ax5.plot(angle, H_comp[:,0], linewidth=5, label= "Layer 2", color="#0000CC")
    ax5.plot(angle, H_comp[:,1], linewidth=5, label= "Layer 1", color="#800000")
    ax5.grid(True)
    ax5.set_ylabel("Intensity (a.u.)", fontsize=50)
    ax5.set_xlabel("Emission Angle (°)", fontsize=50)
    ax5.tick_params(axis="x", labelsize=50)
    ax5.tick_params(axis="y", labelsize=50)
    ax5.legend( prop={"size":50})


    fig6, ax6 = plt.subplots()
      
    df_norm=pd.read_csv("I:\\second_paper\\Figures\\comperison\\comp_layer1_norm.csv")
    ax6.plot(df_norm[" energy"][:], df_norm["layer1"][:], linewidth=5, label="Layer 1 Bayesian Scan", color="#E74945")
    ax6.plot(df_norm[" energy"][:], df_norm["layer1_std"][:], linewidth=5, label= "Layer 1 Standard Scan", color="#800000")
    # ax6.plot(df_norm[" energy"][:], df_norm["layer1"][:] / df_norm["layer1_std"][:], linewidth=5, label= "Ratio Spectrum (Layer 1 Bo / Layer 1 Std.)", color="#800000")
    ax6.grid(True)
    # ax6.set_ylabel("Intensity (a.u.)", fontsize=50)
    # ax6.set_ylabel("Ratio", fontsize=50)
    ax6.set_ylabel("normalized"+ " " + u"$\u03bc$"+ "(E)", fontsize=50)
    ax6.set_xlabel("Energy (eV)", fontsize=50)
    ax6.tick_params(axis="x", labelsize=50)
    ax6.tick_params(axis="y", labelsize=50)
    ax6.legend( prop={"size":45})
    
    fig7, ax7 = plt.subplots() 
    
    
    """ (LAyer 1 0.011, layer 2 0.02)If the root mean square error (RMSE) between two spectra is 0.02, it means that, on average, the intensity values of the spectra differ by approximately 0.02 units.

    The RMSE is a measure of the overall difference between two sets of values, in this case, the intensity values of the two spectra. A smaller RMSE indicates a smaller average difference between the spectra, while a larger RMSE indicates a larger average difference.

    In your case, an RMSE of 0.02 suggests that the spectra are relatively similar, with a small average difference in intensity values. However, the interpretation of the RMSE value depends on the context of your specific data and the range of intensity values. It's important to consider the magnitude and scale of the intensity values to determine the practical significance of the RMSE in relation to your specific application or analysis."""
    
    df_norm=pd.read_csv("I:\\second_paper\\Figures\\comperison\\comp_layer2_norm.csv")
    # ax7.plot(df_norm[" energy"][:], df_norm["layer2"][:], linewidth=5, label="Layer 2 Bayesian Scan", color="#8095FC")
    # ax7.plot(df_norm[" energy"][:], df_norm["layer2_std"][:], linewidth=5, label= "Layer 2 Standard Scan", color="#0000CC")
    ax7.plot(df_norm[" energy"][:], df_norm["layer2"][:] / df_norm["layer2_std"][:], linewidth=5, label= "Ratio Spectrum (Layer 2 Bo / Layer 2 Std.)", color="#0000CC")
    ax7.grid(True)
    # ax6.set_ylabel("Intensity (a.u.)", fontsize=50)
    ax7.set_ylabel("Ratio", fontsize=50)
    # ax7.set_ylabel("normalized"+ " " + u"$\u03bc$"+ "(E)", fontsize=50)
    ax7.set_xlabel("Energy (eV)", fontsize=50)
    ax7.tick_params(axis="x", labelsize=50)
    ax7.tick_params(axis="y", labelsize=50)
    ax7.legend( prop={"size":45})
    
    """"The ratio spectrum is obtained by dividing the intensity values of Spectrum 1 by the intensity values of Spectrum 2 at each energy point.
    A ratio greater than 1 indicates that Spectrum 1 has higher intensity compared to Spectrum 2 at that energy point.
    Conversely, a ratio less than 1 suggests that Spectrum 1 has lower intensity compared to Spectrum 2. 
    The magnitude of the ratio indicates the extent of the difference between the two spectra at each energy point. 
    By examining the ratio spectrum, we can identify specific energy regions where the differences between the two spectra are more pronounced."""
    
    
    df_Ref=pd.read_csv("I:\\second_paper\\Figures\\Bayes\\layer2_dat_2.csv")
    ax7.plot(df_Ref["X2"], df_Ref["mea_m_c"], linewidth=5, label="Surface", color="#800000")
    ax7.plot(df_Ref["X1"], df_Ref["ref_cr2o3"], linewidth=5, label= "Ref." + "$Cr_{2}$" + "$O_{3}$" , color="#CC9900")
    ax7.grid(True)
    ax7.set_ylabel("normalized"+ " " + u"$\u03bc$"+ "(E)", fontsize=50)
    ax7.set_xlabel("Energy (eV)", fontsize=50)
    ax7.tick_params(axis="x", labelsize=50)
    ax7.tick_params(axis="y", labelsize=50)
    ax7.legend( prop={"size":45})
    
     
    y = np.linspace(5975, 6025, 26)
    x = np.linspace(0, 1.47, 264)
    X,Y = np.meshgrid(x, y)
    Z=df
    for i in range(0,Z.shape[1],26):
        ax3.plot(X[:,i], y, Z.iloc[:,i] , linewidth=5)
        
    ax3.set_zlabel("Intensity (a.u.)", fontsize=30, labelpad=35)
    ax3.set_xlabel("Emission Angle (°)", fontsize=30, labelpad=35)
    ax3.set_ylabel("Energy(eV)", fontsize=30, labelpad=35)
    ax3.tick_params(axis="both", labelsize=30)
    ax3.contourf(X, Y, Z, 26, zdir='z', offset=0, cmap="tab20c", alpha = 0.3)
    ax3.invert_xaxis()
    ax3.invert_yaxis()



"""max_error = np.max(np.abs(spectrum1 - spectrum2)) 
The maximum error between the two spectra is [max_error], indicating the largest difference in intensity values observed between the spectra across all energy points. 
This value represents the maximum deviation or discrepancy between the two spectra.
 Points with a difference greater than the maximum error are likely to contribute the most to the overall dissimilarity between the spectra. 
 By identifying and analyzing these points, we can gain insights into specific energy regions where the largest disparities exist.

"""




"""import numpy as np
import matplotlib.pyplot as plt

# Example XANES spectra data
energy = np.array([7710, 7720, 7730, 7740, 7750])
spectrum1 = np.array([0.4, 0.5, 0.7, 0.9, 0.8])
spectrum2 = np.array([0.6, 0.8, 1.0, 1.2, 1.1])

# Calculate the difference between the spectra
difference_spectrum = np.abs(spectrum1 - spectrum2)

# Plot the difference spectrum
plt.bar(energy, difference_spectrum)
plt.xlabel('Energy')
plt.ylabel('Difference')
plt.title('Difference Plot')
plt.grid(True)

# Display the plot
plt.show()

"The difference plot illustrates the absolute differences between the two spectra. 
Each bar in the plot represents the magnitude of the difference between the intensity values of the spectra at a specific energy point. 
A taller bar indicates a larger difference between the spectra at that energy point, while a shorter bar suggests a smaller difference. 
By examining the heights of the bars, we can identify the energy regions where the spectra exhibit the most pronounced changes. 
This visual representation allows for a quick assessment of the overall variations and provides insights into the specific energy
 points where the differences between the spectra are most significant."

"""

def get_region_of_int(file_names, chan_min, chan_max, progress_callback=None):
    
    region=[]
    final_data=[]

    total_files = len(file_names)
    for index, x in enumerate(file_names, start=1):
    
        region.append(open_read_data(x)[:, :, chan_min:chan_max])
        if progress_callback is not None:
            progress_callback(index, total_files, x)

    for x in region:
    
        for i in range(264):
        
            final_data.append(np.sum(np.sum(x, axis=2)[:,i]))    
            
    return final_data, region
  
    pass

def get_energy_json(json_):
    
    energy=[]

    for i in json_["params"].tolist():
        
        energy.append(next(iter(i.values())))
        
    return energy


def get_gauss_res(label, color):
    
    pred_data=[]
    
    for i in range(2):
        
        y_pred, sigma, xgrid=gaussian_regression(energy, W_comp.T[i], min(energy), max(energy), 600)
        pred_data.append(y_pred)
        plt.plot([x+43 for x in xgrid], y_pred, label= label[i], linewidth=5, color=color[i])
        plt.grid(True)
        plt.ylabel("Intensity (a.u.)", fontsize=50)
        plt.xlabel("Energy (eV)", fontsize=50)
        plt.tick_params(axis="x", labelsize=50)
        plt.tick_params(axis="y", labelsize=50)
        plt.legend( prop={"size":50})
        
    return pred_data, xgrid






def standart_scan(data, ene_min, ene_max):
    
    final_data=np.asarray(data).reshape(60,264)
    nmf_h, nmf_w=nmf_(final_data, alpha_W = 0.1, alpha_H=0)
    pred_data=[]
    for i in range(2):
    
        y_pred, sigma, xgrid=gaussian_regression(list(range(ene_min,ene_max,1)), nmf_w.T[i], ene_min, ene_max, 600)
        pred_data.append(y_pred)
        plt.scatter(np.linspace(ene_min,ene_max,600),y_pred/max(y_pred), linewidth=3, label="Standart_comp"+str(i))
 
    plt.xlabel("Energy (eV)", size=25)
    plt.ylabel("Intenstiy (a.u.)", size=25)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.grid(True)
    plt.legend(fontsize=25)
    
    return pred_data


def depth_calc(delta, beta, wave_number):
    
    pi = np.pi
      
    n= 1-delta + beta*1j
    
    def extinction_depth(ang):
        
        return wave_number / (4*pi*np.imag(np.sqrt(n**2 - np.cos(ang)**2))) 
    
    list__=[]
    
    for i in np.linspace(0,1.188,217):
        
        list__.append(extinction_depth(np.deg2rad(i)))
        
    return list__


def build_energy_axis(energy_min, energy_max, number_of_points):
    if number_of_points <= 0:
        return []

    requested = list(range(int(energy_min), int(energy_max) + 1, 1))
    if len(requested) == number_of_points:
        return requested

    return np.linspace(float(energy_min), float(energy_max), number_of_points).tolist()


def read_bo_log(log_file):
    energies = []
    targets = []

    with open(log_file, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            params = record.get("params", {})
            if not params:
                continue

            energy = float(next(iter(params.values())))
            if energy < 100:
                energy *= 1000

            energies.append(energy)
            targets.append(float(record["target"]))

    if not energies:
        raise ValueError("The selected BO log does not contain usable params/target entries.")

    return energies, targets


def component_label(component_index, n_components):
    """Return old layer labels for the two-layer case, otherwise generic component labels."""
    component_index = int(component_index)
    n_components = int(n_components)
    if n_components == 2:
        # This keeps the convention used in the original plots:
        # W/H component 0 was shown as Layer 2 and component 1 as Layer 1.
        return ["Layer 2", "Layer 1"][component_index]
    return f"Component {component_index + 1}"


def gpr_on_nmf_layers(energy_axis, w_comp, step=600):
    """Fit one independent GPR to each NMF W component/layer spectrum.

    Parameters
    ----------
    energy_axis : array-like
        Energy values aligned with the rows of ``w_comp``. For BO-informed scans
        this must be the BO energy list after sorting, not the BO optimizer target.
    w_comp : array-like, shape (n_energy_points, n_components)
        NMF W matrix. Each column is one layer/component spectrum over energy.
    step : int
        Number of points in the dense GPR grid.

    Returns
    -------
    list[dict]
        One dictionary per NMF component containing observed values, GPR mean,
        standard deviation, and the dense x-grid.
    """
    energy_values = np.asarray(energy_axis, dtype=float)
    w_values = np.asarray(w_comp, dtype=float)

    if w_values.ndim != 2:
        raise ValueError("w_comp must be a 2D array with shape (n_energy_points, n_components).")
    if len(energy_values) != w_values.shape[0]:
        raise ValueError(
            f"Energy axis length ({len(energy_values)}) does not match NMF W rows ({w_values.shape[0]})."
        )

    sort_index = np.argsort(energy_values)
    energy_sorted = energy_values[sort_index]
    w_sorted = w_values[sort_index, :]

    results = []
    for component_index in range(w_sorted.shape[1]):
        y_observed = w_sorted[:, component_index]
        y_pred, sigma, xgrid = gaussian_regression(
            energy_sorted,
            y_observed,
            float(np.min(energy_sorted)),
            float(np.max(energy_sorted)),
            int(step),
        )
        results.append(
            {
                "component_index": component_index,
                "energy": energy_sorted,
                "observed": y_observed,
                "xgrid": xgrid,
                "mean": y_pred,
                "sigma": sigma,
            }
        )

    return results


def _safe_export_name(name):
    cleaned = "".join(char if char.isalnum() else "_" for char in str(name).lower())
    return "_".join(part for part in cleaned.split("_") if part)


def _plot_last_scan_region(ax, analysis, angle):
    scan_regions = analysis["region"]
    energy_axis = analysis["energy"]
    last_region = scan_regions[-1]
    last_profile = np.sum(np.sum(last_region, axis=2), axis=0)
    ax.imshow(
        np.sum(last_region, axis=2),
        extent=[angle.min(), angle.max(), 0, max(last_profile)],
        aspect="auto",
    )
    ax.plot(angle, last_profile, color="#c84c2f", linewidth=2, label=f"{energy_axis[-1]:.2f} eV")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_xlabel("Emission Angle (deg)")
    ax.grid(True, alpha=0.25)
    ax.legend()


def _plot_sample_scan_profiles(ax, analysis, angle):
    scan_regions = analysis["region"]
    energy_axis = analysis["energy"]
    step = max(1, len(scan_regions) // 6)
    for index in range(0, len(scan_regions), step):
        profile = np.sum(np.sum(scan_regions[index], axis=2), axis=0)
        ax.plot(angle, profile, linewidth=1.5, label=f"{energy_axis[index]:.2f} eV")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_xlabel("Emission Angle (deg)")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)


def _plot_nmf_w(ax, energy_sorted, w_comp, colors, nmf_components):
    for component_index in range(nmf_components):
        label = component_label(component_index, nmf_components)
        ax.plot(
            energy_sorted,
            w_comp[:, component_index],
            marker="o",
            linewidth=1.5,
            label=label,
            color=colors[component_index],
        )
    ax.set_title("NMF W matrix - layer spectra over energy")
    ax.set_ylabel("Weight")
    ax.set_xlabel("Energy (eV)")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)


def _plot_nmf_h(ax, angle, h_comp, colors, nmf_components):
    for component_index in range(nmf_components):
        ax.plot(
            angle,
            h_comp[:, component_index],
            linewidth=2,
            label=component_label(component_index, nmf_components),
            color=colors[component_index],
        )
    ax.set_title("NMF H matrix - angular layer profiles")
    ax.set_ylabel("Component intensity")
    ax.set_xlabel("Emission Angle (deg)")
    ax.grid(True, alpha=0.25)
    ax.legend()


def _plot_layer_gpr(ax, result, colors, nmf_components, bo_log):
    component_index = result["component_index"]
    label = component_label(component_index, nmf_components)
    color = colors[component_index]
    xgrid = result["xgrid"]
    y_pred = result["mean"]
    sigma = result["sigma"]
    ax.plot(xgrid, y_pred, linewidth=2, color=color, label=f"{label} GPR mean")
    ax.fill_between(
        xgrid,
        y_pred - 1.96 * sigma,
        y_pred + 1.96 * sigma,
        color=color,
        alpha=0.15,
        label="95% confidence",
    )
    ax.scatter(
        result["energy"],
        result["observed"],
        s=34,
        color=color,
        edgecolors="black",
        linewidths=0.4,
        label=f"{label} NMF points",
        zorder=3,
    )
    title_prefix = "BO-informed" if bo_log else "Scan-informed"
    ax.set_title(f"{title_prefix} GPR fitted to NMF {label} spectrum")
    ax.set_ylabel("NMF weight")
    ax.set_xlabel("Energy (eV)")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)


def prepare_analysis_outputs(analysis, include_nmf=True, nmf_components=2, use_gpr=False):
    angle = np.linspace(0, 1.47, 264)
    energy_axis = analysis["energy"]
    energy_sorted = analysis.get("energy_sorted", sorted(energy_axis))
    dataframe = analysis["dataframe"]
    bo_log = analysis.get("bo_log")
    nmf_components = int(nmf_components)
    needs_nmf = include_nmf or use_gpr
    h_comp = None
    w_comp = None
    colors = None
    layer_gpr_results = []

    if needs_nmf:
        h_comp, w_comp = nmf_(dataframe, alpha_H=0.1, alpha_W=0, n_components=nmf_components)
        colors = plt.cm.tab10(np.linspace(0, 1, nmf_components))

    if use_gpr:
        if w_comp is None:
            raise ValueError("Layer-wise GPR requires NMF results. Enable NMF or keep use_gpr=True.")
        layer_gpr_results = gpr_on_nmf_layers(energy_sorted, w_comp, step=600)

    return {
        "angle": angle,
        "energy_sorted": energy_sorted,
        "nmf_components": nmf_components,
        "h_comp": h_comp,
        "w_comp": w_comp,
        "colors": colors,
        "layer_gpr_results": layer_gpr_results,
        "bo_log": bo_log,
        "include_nmf": include_nmf,
        "use_gpr": use_gpr,
    }


def create_individual_figures(analysis, outputs):
    figures = []
    angle = outputs["angle"]
    nmf_components = outputs["nmf_components"]
    title_name = Path(analysis["directory"]).name or analysis["directory"]

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _plot_last_scan_region(ax, analysis, angle)
    fig.suptitle(f"{title_name} - last scan region")
    figures.append(("last_scan_region", fig))

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _plot_sample_scan_profiles(ax, analysis, angle)
    fig.suptitle(f"{title_name} - scan profiles")
    figures.append(("scan_profiles", fig))

    if outputs["include_nmf"]:
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        _plot_nmf_w(ax, outputs["energy_sorted"], outputs["w_comp"], outputs["colors"], nmf_components)
        fig.suptitle(f"{title_name} - NMF W")
        figures.append(("nmf_w_matrix", fig))

        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        _plot_nmf_h(ax, angle, outputs["h_comp"], outputs["colors"], nmf_components)
        fig.suptitle(f"{title_name} - NMF H")
        figures.append(("nmf_h_matrix", fig))

    if outputs["use_gpr"]:
        for result in outputs["layer_gpr_results"]:
            label = component_label(result["component_index"], nmf_components)
            fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
            _plot_layer_gpr(ax, result, outputs["colors"], nmf_components, outputs["bo_log"])
            fig.suptitle(f"{title_name} - GPR {label}")
            figures.append((f"gpr_{_safe_export_name(label)}", fig))

    return figures


def export_analysis_csvs(output_directory, outputs):
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    written = []
    nmf_components = outputs["nmf_components"]

    if outputs["h_comp"] is not None and outputs["w_comp"] is not None:
        for component_index in range(nmf_components):
            label = component_label(component_index, nmf_components)
            suffix = _safe_export_name(label)
            w_frame = pd.DataFrame(
                {
                    "energy_eV": outputs["energy_sorted"],
                    "nmf_weight": outputs["w_comp"][:, component_index],
                }
            )
            w_path = output_directory / f"nmf_w_{suffix}.csv"
            w_frame.to_csv(w_path, index=False)
            written.append(w_path)

            h_frame = pd.DataFrame(
                {
                    "emission_angle_deg": outputs["angle"],
                    "component_intensity": outputs["h_comp"][:, component_index],
                }
            )
            h_path = output_directory / f"nmf_h_{suffix}.csv"
            h_frame.to_csv(h_path, index=False)
            written.append(h_path)

    for result in outputs["layer_gpr_results"]:
        label = component_label(result["component_index"], nmf_components)
        suffix = _safe_export_name(label)
        observed_frame = pd.DataFrame(
            {
                "energy_eV": result["energy"],
                "nmf_observed": result["observed"],
            }
        )
        observed_path = output_directory / f"gpr_observed_{suffix}.csv"
        observed_frame.to_csv(observed_path, index=False)
        written.append(observed_path)

        gpr_frame = pd.DataFrame(
            {
                "energy_eV": result["xgrid"],
                "gpr_mean": result["mean"],
                "gpr_sigma": result["sigma"],
                "gpr_lower_95": result["mean"] - 1.96 * result["sigma"],
                "gpr_upper_95": result["mean"] + 1.96 * result["sigma"],
            }
        )
        gpr_path = output_directory / f"gpr_fit_{suffix}.csv"
        gpr_frame.to_csv(gpr_path, index=False)
        written.append(gpr_path)

    return written


def analyze_scan(
    scan_directory,
    chan_min=195,
    chan_max=215,
    energy_min=5980,
    energy_max=6040,
    bo_log_file=None,
    progress_callback=None,
):
    file_names = sort_scan_files(find_files(scan_directory))
    if not file_names:
        raise FileNotFoundError("No .h5 files were found in the selected directory.")
    if progress_callback is not None:
        progress_callback(0, len(file_names), None)

    bo_log = None
    if bo_log_file:
        bo_energy, bo_target = read_bo_log(bo_log_file)
        bo_log = {
            "file": bo_log_file,
            "energy": bo_energy,
            "target": bo_target,
        }
        energy_axis = bo_energy[:len(file_names)]
        if len(energy_axis) != len(file_names):
            raise ValueError(
                f"BO log has {len(bo_energy)} energy points, but the scan folder has {len(file_names)} h5 files."
            )
    else:
        energy_axis = build_energy_axis(energy_min, energy_max, len(file_names))

    final_data, scan_regions = get_region_of_int(
        file_names,
        int(chan_min),
        int(chan_max),
        progress_callback=progress_callback,
    )
    dataframe = create_dataframe(final_data, 264, len(file_names), energy_axis)
    energy_sorted = sorted(energy_axis)

    return {
        "directory": scan_directory,
        "files": file_names,
        "energy": energy_axis,
        "energy_sorted": energy_sorted,
        "final_data": final_data,
        "region": scan_regions,
        "dataframe": dataframe,
        "chan_min": int(chan_min),
        "chan_max": int(chan_max),
        "bo_log": bo_log,
    }


def plot_analysis_summary_from_outputs(analysis, outputs):
    angle = outputs["angle"]
    nmf_components = outputs["nmf_components"]
    layer_gpr_results = outputs["layer_gpr_results"]
    include_nmf = outputs["include_nmf"]
    use_gpr = outputs["use_gpr"]

    rows = 2
    if include_nmf:
        rows += 2
    if use_gpr:
        rows += len(layer_gpr_results)

    figure_height = 2.6 * rows
    fig, axes = plt.subplots(rows, 1, figsize=(11, figure_height), constrained_layout=True)
    axes = np.atleast_1d(axes)

    _plot_last_scan_region(axes[0], analysis, angle)
    _plot_sample_scan_profiles(axes[1], analysis, angle)

    axis_index = 2

    if include_nmf:
        _plot_nmf_w(
            axes[axis_index],
            outputs["energy_sorted"],
            outputs["w_comp"],
            outputs["colors"],
            nmf_components,
        )
        axis_index += 1

        _plot_nmf_h(axes[axis_index], angle, outputs["h_comp"], outputs["colors"], nmf_components)
        axis_index += 1

    if use_gpr:
        for result in layer_gpr_results:
            _plot_layer_gpr(
                axes[axis_index],
                result,
                outputs["colors"],
                nmf_components,
                outputs["bo_log"],
            )
            axis_index += 1

    fig.suptitle(Path(analysis["directory"]).name or analysis["directory"])
    fig._gexanes_export_payload = outputs
    return fig


def plot_analysis_summary(analysis, include_nmf=True, nmf_components=2, use_gpr=False):
    outputs = prepare_analysis_outputs(
        analysis,
        include_nmf=include_nmf,
        nmf_components=nmf_components,
        use_gpr=use_gpr,
    )
    return plot_analysis_summary_from_outputs(analysis, outputs)



###################################################################################################

"""For the calculation of depth range:
    
        Wavenumber of the emitted signal in nm
        Complex refraction index of the analysed layer """

wave_number_cr_nm= 0.2289653  

### Pure Cr######
density_cr=7.22
delta_cr = 0.00004264
beta_cr = 0.00000108
    
###### CrO3 #####
density_cro3=2.77
delta_cro3 = 0.00001812
beta_cro3 = 0.00000031

###### Cr2O3 #####
density_cr2o3=5.22
delta_cr2o3 = 0.00003311
beta_cr2o3 = 0.00000065

###############

file = "E:\\RUB_standardscan_less_149.h5"


def run_default_analysis():
    analysis = analyze_scan(directory, chan_min=195, chan_max=215, energy_min=5980, energy_max=6040)
    globals()["energy"] = analysis["energy"]
    globals()["file_names"] = sorted(find_files(directory))
    globals()["file_names_"] = analysis["files"]
    globals()["final_data"] = analysis["final_data"]
    globals()["region"] = analysis["region"]
    globals()["df"] = analysis["dataframe"]
    return analysis


if __name__ == "__main__":
    result = run_default_analysis()
    print(f"Loaded {len(result['files'])} h5 files from {result['directory']}")
# data_bay_sum = pd.read_json(dir_bayes, lines=True)
# target=data_bay_sum["target"].values
# energy=get_energy_json(data_bay_sum)
# df=create_dataframe(final_data, 264, 61, energy)



# H_comp, W_comp = nmf_(df, alpha_W = 0.1, alpha_H = 0)

# plt.plot(energy, [x/max(W_comp.T[1]) for x in W_comp.T[1]], label="20 min std scan")
# plt.plot(xgrid, y_pred, label="20 min std scan_gpr")

# data={"Energy": energy, "Target": [x/max(W_comp.T[1]) for x in W_comp.T[1]]}
# dd_ = pd.DataFrame(data)
# dd_.to_csv("C:\\Users\\ccakir\\Desktop\\Folders\\new_results_GEXANES\\1_min_std_.txt")

# xgrid=np.linspace(5980,6040,60)
# new_comp=[x/max(W_comp.T[1]) for x in W_comp.T[1]]
# kernel = ConstantKernel(1) * (Matern(nu=1.5)+WhiteKernel(1))
# gp = GaussianProcessRegressor(kernel=kernel)
# gp.fit(np.array(sorted(energy)).reshape(-1,1), new_comp)
# y_pred, sigma = gp.predict(np.array(xgrid).reshape(-1,1), return_std=True)


"""this kernel works with if the y_values less then 1 divide something to get that values"""


# new_comp_ = [x/max(W_comp.T[1]) for x in W_comp.T[1]]
# xgrid=np.linspace(5933,5993,60)
# energy_1min = [x for x in range(5933,5993,1)]
# kernel = ConstantKernel(1) * (Matern(nu=1.5)+WhiteKernel(1))
# gp = GaussianProcessRegressor(kernel=kernel)
# gp.fit(np.array(sorted(energy_1min)).reshape(-1,1), new_comp_)
# y_pred, sigma = gp.predict(np.array(xgrid).reshape(-1,1), return_std=True)


# plt.plot(energy_1min, new_comp_, label="NMF result 1 min")
# plt.plot(xgrid, y_pred, label = "GPR on NMF result 1 min")


# num_comp=W_comp.shape[1]
# data, xgrid = get_gauss_res(["Layer 2","Layer 1"], ["#0000CC", "#800000"])

# xgrid=np.linspace(5933,5993,60)

# figs , axs = plt.subplots(2,1,figsize=(16,9), gridspec_kw={'height_ratios': [2, 1]})

# kernel = ConstantKernel(1) * (Matern(nu=1.5))
# gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2)
# gp.set_params(alpha=1.57e-7)
# gp.fit(np.array(energy).reshape(-1,1), target)
# y_pred, sigma = gp.predict(np.array(xgrid).reshape(-1,1), return_std=True)
# axs[0].plot([x + 42 for  x in xgrid], y_pred, label="Mean", linewidth= 5)
# axs[0].plot([x + 42 for x in xgrid], y_pred - 1.96 * sigma, linewidth =5, color="#2FC375", label="Lower Confidence Interval")
# axs[0].plot([x + 42 for x in xgrid], y_pred + 1.96 * sigma, linewidth =5, color="#124A2D", label="Upper Confidence Interval")
# axs[0].fill_between(
#     [x + 42 for x in xgrid],
#     y_pred - 1.96 * sigma,
#     y_pred + 1.96 * sigma,
#     alpha=0.3,
#     label= "95% Confidence Interval", 
#     color="#93E5BA"
# )
# axs[0].scatter([x + 42 for x in np.array(energy[0:24]).reshape(-1,1)], target[0:24], label="Observed Points", s=180, color="red", zorder=4)
# axs[0].set_ylabel("Intensity (a.u.)", fontsize=50)
# axs[0].set_xlabel("Energy (eV)", fontsize=50)
# axs[0].tick_params(axis="x", labelsize=50)
# axs[0].tick_params(axis="y", labelsize=50)
# # axs[0].legend( prop={"size":40})
# axs[0].grid(True)

# # axs[1].scatter([x + 42 for x in np.array(energy[7]).reshape(-1,1)], target[7], s=500, marker="*", color ="gold", label="Next best ")

# axs[1].plot([x + 42 for x in xgrid], y_pred + 100 * sigma, linewidth =5, color="#A2A94D", label="Utility Function")
# # axs[1].scatter([x + 42 for x in np.array(energy[24]).reshape(-1,1)], max(y_pred + 100 * sigma), s=1200, marker="*", color ="gold", label="Next Best Guess", zorder=7)
# axs[1].set_ylabel("Utility", fontsize=50)
# # axs[1].set_ylim(0.28,0.91)
# axs[1].set_xlabel("Energy (eV)", fontsize=50)
# axs[1].tick_params(axis="x", labelsize=50)
# axs[1].tick_params(axis="y", labelsize=50)
# # axs[1].legend( prop={"size":40}, loc='upper center', bbox_to_anchor=(0.5, -0.05),
# #           fancybox=True, shadow=True, ncol=2)
# axs[1].grid(True)


# figs, axs = plt.subplots(5,1,figsize=(16,9))
# axs[0].plot([x + 42 for  x in xgrid], y_pred, label="\u03bc(x)", linewidth= 5)
# axs[1].plot([x + 42 for  x in xgrid], sigma, label="\u03A3(x)", linewidth= 5)
# axs[2].plot([x + 42 for x in xgrid], y_pred + 1 * sigma, linewidth =5, label="\u03BA = 1")
# axs[3].plot([x + 42 for x in xgrid], y_pred + 10 * sigma, linewidth =5, label="\u03BA = 10")
# axs[4].plot([x + 42 for x in xgrid], y_pred + 100 * sigma, linewidth =5, label="\u03BA = 100")
# for i in range(5):
    
#     axs[i].legend(loc=2, prop={"size":25})
# axs[0].set_ylabel("Intensity (a.u.)", fontsize=15)    
# axs[1].set_ylabel("Standard Deviation", fontsize=15)  
# axs[2].set_ylabel("UCB(x)", fontsize=15)  
# axs[3].set_ylabel("UCB(x)", fontsize=15)  
# axs[4].set_ylabel("UCB(x)", fontsize=15)  
# axs[4].set_xlabel("Energy (eV)", fontsize=20)

# kernel = ConstantKernel(1) * (Matern(nu=1.5))
# gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2)
# gp.set_params(alpha=1e-5)
# gp.fit(np.array(energy[0:25]).reshape(-1,1), target[0:25])
# y_pred, sigma = gp.predict(np.array(xgrid).reshape(-1,1), return_std=True)
# plt.plot([x + 42 for  x in xgrid], y_pred, label="Mean", linewidth= 5)
# plt.plot([x + 42 for x in xgrid], y_pred - 1.96 * sigma, linewidth =5, color="#2FC375", label="Lower Confidence Interval")
# plt.plot([x + 42 for x in xgrid], y_pred + 1.96 * sigma, linewidth =5, color="#124A2D", label="Upper Confidence Interval")
# plt.fill_between(
#     [x + 42 for x in xgrid],
#     y_pred - 1.96 * sigma,
#     y_pred + 1.96 * sigma,
#     alpha=0.3,
#     label= "95% Confidence Interval", 
#     color="#93E5BA"
# )
# plt.scatter([x + 42 for x in np.array(energy[0:25]).reshape(-1,1)], target[0:25], label="Observed Points", s=180, color="red", zorder=4)
# plt.ylabel("Count", fontsize=30)
# plt.xlabel("Energy (eV)", fontsize=30)
# plt.tick_params(axis="x", labelsize=30)
# plt.tick_params(axis="y", labelsize=30)
# plt.legend( prop={"size":30}, loc=4)
# plt.grid(True)



# plt.scatter(np.array(energy[8]).reshape(-1,1), target[8], color="red")

# standart_scan(final_data, ene_min=min(energy_), ene_max=max(energy_))

# plt.plot(depth_calc(delta_cr2o3, beta_cr2o3, wave_number_cr_nm))  

  # data_oxide=pca_features[:,0]

# data_metal=pca_features[:,0]   
