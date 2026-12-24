import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')

# ============================================================
# Loader: read files by base name + changing index
# ============================================================
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_by_index(folder, base_name="P-", start=1, end=5, suffix=".txt"):
    """Read files named base_name + index + suffix from `folder`."""
    frames = []
    for i in range(start, end + 1):
        filename = f"{base_name}{i}{suffix}"
        path = os.path.join(folder, filename)

        if not os.path.exists(path):
            print(f"[skip] {filename} not found")
            continue

        df = pd.read_csv(path, sep="\t")
        df.columns = ["Frequency", "Magnitude", "Phase"]
        df["file_id"] = filename
        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            f"No files found in {folder} matching "
            f"{base_name}[{start}..{end}]{suffix}"
        )

    return pd.concat(frames, ignore_index=True)


# ============================================================
# Load all four conditions
# ============================================================

healthy = load_by_index(os.path.join(BASE_DIR, "Beam_healthy"),
                        base_name="P-", start=1, end=60, suffix=".txt")

d296    = load_by_index(os.path.join(BASE_DIR, "Dateset Beam-signal_Damaged-2.96"), "P-", start=1, end=60, suffix="-1.txt")
d592    = load_by_index(os.path.join(BASE_DIR, "Dataset Beam-signal_Damaged-5.92"), "P-", start=1, end=60, suffix="-2.txt")
d887    = load_by_index(os.path.join(BASE_DIR, "Dataset Beam-signal_Damaged-8.87"), "P-", start=1, end=60, suffix="-3.txt")


# ============================================================
# Part 1: Four subplots, one per condition
# ============================================================

datasets = [
    (healthy, "Healthy", "black"),
    (d296,    "D2.96",   "orange"),
    (d592,    "D5.92",   "green"),
    (d887,    "D8.87",   "purple"),
]
df_ref=healthy[healthy["file_id"]== "P-3.txt"]
df_ref2=healthy[healthy["file_id"]== "P-4.txt"]

def calculate_frac(df_ref,df_dmg,row_start=200,row_end=4000):
    ref_mag =df_ref["Magnitude"].iloc[row_start:row_end].values
    ref_phase=df_ref["Phase"].iloc[row_start:row_end].values
    dmg_mag =df_dmg["Magnitude"].iloc[row_start:row_end].values
    dmg_phase=df_dmg["Phase"].iloc[row_start:row_end].values
    H_u=(10** (ref_mag/20.0))*np.exp(1j*np.deg2rad(ref_phase))
    H_d=(10** (dmg_mag/20.0))*np.exp(1j*np.deg2rad(dmg_phase))
    numerator =np.abs(np.sum(H_d*np.conj(H_u)))**2
    denominator=np.sum(H_u*np.conj(H_u))*np.sum(H_d*np.conj(H_d))
    return float(np.real(numerator/denominator))
results=[]
for df, label, _ in datasets:
    for fid, g in df.groupby("file_id"):
        try:
            frac1 =calculate_frac(df_ref,g)
            frac2 =calculate_frac(df_ref2,g)
            results.append({"Condition":label,"File":fid,"FRAC1":frac1,"FRAC2":frac2})
        except Exception as e:
            print(f"ERRORon{fid}:{e}")
df_results=pd.DataFrame(results)
print(df_results)

data=pd.DataFrame()

data["D1"]=pd.DataFrame(df_results["FRAC1"])
#data["D2"]=pd.DataFrame(df_results1.groupby("Condition")["FRAC2"])
data["D2"]=pd.DataFrame(df_results["FRAC2"])
data["Condition"]=pd.DataFrame(df_results["Condition"])
print(data)

output_path = "c:/Users/Тест/Downloads/Telegram Desktop/FRAC_Excel"

#with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
    #data.to_excel(writer, sheet_name='FRAC Results', index=False)
#data.to_excel(r"c:/Users/Тест/Downloads/Telegram Desktop/FRAC_Excel", index=False)

#data.to_excel(output_path, index=False)
data.to_excel('output.xlsx')
print('Excel File Successfully Created')
