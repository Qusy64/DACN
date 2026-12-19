"""
Compile all 11 cells from the user's notebook code into a clean, valid .ipynb Jupyter notebook file.
"""

import json
from pathlib import Path
import re

def clean_code(text: str) -> str:
    # Normalize double blank lines from copy-paste
    lines = text.split("\n")
    cleaned_lines = []
    prev_blank = False
    for line in lines:
        is_blank = (line.strip() == "")
        if is_blank and prev_blank:
            continue
        cleaned_lines.append(line)
        prev_blank = is_blank
    return "\n".join(cleaned_lines).strip()

def build_notebook():
    prompt_file = Path(r"C:\Users\vanqu\Hoc_tap\DACN\last_user_prompt.txt")
    if not prompt_file.exists():
        raise FileNotFoundError("last_user_prompt.txt not found!")
    
    with open(prompt_file, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Extract chunks based on %%writefile
    wf_matches = list(re.finditer(r"(%%writefile\s+[^\n]+)", raw_text))
    
    # 0. Cell 1: Scanner
    c0 = raw_text[:wf_matches[0].start()]
    # Extract code from c0
    c0_start = c0.find("from pathlib import Path")
    cell_1_code = clean_code(c0[c0_start:])
    
    # 1. Cell 2: data_pipeline.py
    # Ends before !python /kaggle/working/data_pipeline.py
    c1 = raw_text[wf_matches[0].start():wf_matches[1].start()]
    py_run_1 = c1.rfind("!python /kaggle/working/data_pipeline.py")
    cell_2_code = clean_code(c1[:py_run_1])
    cell_3_code = "!python /kaggle/working/data_pipeline.py"
    
    # 2. Cell 4: trust_iov_pipeline.py
    c2 = raw_text[wf_matches[1].start():wf_matches[2].start()]
    py_run_2 = c2.rfind("!python /kaggle/working/trust_iov_pipeline.py")
    cell_4_code = clean_code(c2[:py_run_2])
    cell_5_code = "!python /kaggle/working/trust_iov_pipeline.py"
    
    # 3. Cell 6: partitioner.py
    c3 = raw_text[wf_matches[2].start():wf_matches[3].start()]
    py_run_3 = c3.find("# 1. CIC-IoV2024\n\n!python /kaggle/working/partitioner.py")
    if py_run_3 == -1:
        py_run_3 = c3.find("!python /kaggle/working/partitioner.py")
    cell_6_code = clean_code(c3[:py_run_3])
    cell_7_code = clean_code(c3[py_run_3:])
    
    # 4. Cell 8: export_reports.py
    c4 = raw_text[wf_matches[3].start():wf_matches[4].start()]
    cell_8_code = clean_code(c4)
    
    # 5. Cell 9: fedavg.py + Cell 10 & 11
    c5 = raw_text[wf_matches[4].start():]
    # In c5, find where fedavg.py ends and experiments list begins
    exp_start = c5.find("experiments = [")
    cell_9_code = clean_code(c5[:exp_start])
    
    rest = c5[exp_start:]
    # Cell 10 ends before Cell 11: import torch
    audit_start = rest.find("import torch\n\nfrom pathlib import Path\n\n\n\nsample_ckpts")
    if audit_start == -1:
        audit_start = rest.find("import torch\n\nfrom pathlib import Path")
    if audit_start == -1:
        audit_start = rest.find("sample_ckpts = [")
        audit_start = rest.rfind("import torch", 0, audit_start)
        
    cell_10_code = clean_code(rest[:audit_start])
    cell_11_code = clean_code(rest[audit_start:].replace("</USER_REQUEST>", "").split("<ADDITIONAL_METADATA>")[0])
    
    # Fix the target_col in cell_9_code if it is "IsAttacking"
    # Ensure Trust-IoV uses multiclass_attack_type and 4 classes
    cell_9_code = cell_9_code.replace(
        'target_col = "IsAttacking"',
        'target_col = "multiclass_attack_type"'
    )
    
    # Check if Trust-IoV label handling needs the canonical 4 classes:
    # Let's inspect cell_9_code around class_names
    old_target_setup = '''    else:
        train_stride = 2
        target_col = "multiclass_attack_type"
        raw_tr = pd.read_csv(tr_file, low_memory=False)
        raw_te = pd.read_csv(te_file, low_memory=False)
        train_df = preprocess_trust_iov_df(raw_tr, reference_df=raw_tr)
        test_df = preprocess_trust_iov_df(raw_te, reference_df=raw_tr)'''
    
    canonical_target_setup = '''    else:
        train_stride = 2
        target_col = "multiclass_attack_type"
        raw_tr = pd.read_csv(tr_file, low_memory=False)
        raw_te = pd.read_csv(te_file, low_memory=False)
        for df in (raw_tr, raw_te):
            if "multiclass_attack_type" in df.columns:
                df["multiclass_attack_type"] = df["multiclass_attack_type"].astype(str).str.strip().replace({
                    "ON_OFF_SELF_PROMOTING": "SELF_PROMOTING"
                })
            else:
                conds = [
                    (df["MaliciousVehicle"] == 0) | (df["IsAttacking"] == "No"),
                    (df["MaliciousVehicle"] == 1) & (df["AttackType"] == "On-Off"),
                    (df["MaliciousVehicle"] == 1) & (df["AttackType"] == "Self-promoting"),
                    (df["MaliciousVehicle"] == 1) & (df["AttackType"] == "Opportunistic"),
                ]
                df["multiclass_attack_type"] = np.select(conds, ["BENIGN", "ON_OFF", "SELF_PROMOTING", "OPPORTUNISTIC"], default="BENIGN")
        train_df = preprocess_trust_iov_df(raw_tr, reference_df=raw_tr)
        test_df = preprocess_trust_iov_df(raw_te, reference_df=raw_tr)'''
        
    if old_target_setup in cell_9_code:
        cell_9_code = cell_9_code.replace(old_target_setup, canonical_target_setup)

    old_le_setup = '''    class_names = sorted(train_df[target_col].unique().tolist())
    le = LabelEncoder()
    le.fit(class_names)'''
    
    canonical_le_setup = '''    if args.dataset == "trustiov":
        class_names = ["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]
        le = LabelEncoder()
        le.fit(class_names)
    else:
        class_names = sorted(train_df[target_col].unique().tolist())
        le = LabelEncoder()
        le.fit(class_names)'''
        
    if old_le_setup in cell_9_code:
        cell_9_code = cell_9_code.replace(old_le_setup, canonical_le_setup)
        
    # Replace broken bullet points if any
    bullet_clean = lambda s: s.replace("", "•")
    
    cells_data = [
        {"type": "markdown", "source": "# Federated Learning for Intrusion Detection in IoV (FL-IoV Benchmark)\n\nThis notebook benchmarks **FedAvg** across standard deep learning architectures (**MLP, 1D-CNN, GRU**) on two canonical IoV intrusion detection datasets:\n1. **CIC-IoV2024**: Hexadecimal CAN bus telemetry under 6 attack sessions (10 Communication Rounds).\n2. **Trust-IoV**: Multi-agent V2X trust evaluation under 4 behavioral classes (`BENIGN`, `ON_OFF`, `OPPORTUNISTIC`, `SELF_PROMOTING`) across 30 Communication Rounds.\n\nEvaluation is performed under **Client-Wise Dirichlet Partitioning** ($\\\\alpha \\in \\{0.5, 0.1, 0.01\\}$) across both fleet scales ($K = 10$ and $K = 100$)."},
        {"type": "markdown", "source": "## 1. Environment & Input Data Scanner"},
        {"type": "code", "source": bullet_clean(cell_1_code)},
        {"type": "markdown", "source": "## 2. CIC-IoV2024 Preprocessing Pipeline (`data_pipeline.py`)"},
        {"type": "code", "source": bullet_clean(cell_2_code)},
        {"type": "markdown", "source": "### Run CIC-IoV2024 Data Preprocessing"},
        {"type": "code", "source": bullet_clean(cell_3_code)},
        {"type": "markdown", "source": "## 3. Trust-IoV Preprocessing Pipeline (`trust_iov_pipeline.py`)"},
        {"type": "code", "source": bullet_clean(cell_4_code)},
        {"type": "markdown", "source": "### Run Trust-IoV Data Preprocessing"},
        {"type": "code", "source": bullet_clean(cell_5_code)},
        {"type": "markdown", "source": "## 4. Federated Data Partitioner (`partitioner.py`)\nGenerates Dirichlet non-IID partitions for $K=10$ and $K=100$ clients across $\\alpha \\in \\{0.5, 0.1, 0.01\\}$."},
        {"type": "code", "source": bullet_clean(cell_6_code)},
        {"type": "markdown", "source": "### Execute Partitions & Display Visualizations"},
        {"type": "code", "source": bullet_clean(cell_7_code)},
        {"type": "markdown", "source": "## 5. Multi-Sheet Excel Report Generator (`export_reports.py`)\nExports Master 7 Factors, Class-wise breakdown, $4\\times 4$ and $6\\times 6$ Confusion Matrices, and Round Trajectories."},
        {"type": "code", "source": bullet_clean(cell_8_code)},
        {"type": "markdown", "source": "## 6. Federated Learning Engine (`fedavg.py`)\nSimulates FedAvg with per-round real-time unthrottled console logging and checkpointing (`round_01.pt` .. `round_R.pt` + `best_model.pt`)."},
        {"type": "code", "source": bullet_clean(cell_9_code)},
        {"type": "markdown", "source": "## 7. Multi-Trial Benchmark Execution Loop (12 Trials)\nExecutes all 12 experimental combinations and generates final formatted Excel reports."},
        {"type": "code", "source": bullet_clean(cell_10_code)},
        {"type": "markdown", "source": "## 8. Checkpoint Integrity Audit\nVerifies physical existence and metadata integrity of model checkpoints."},
        {"type": "code", "source": bullet_clean(cell_11_code)},
    ]
    
    # Construct notebook JSON
    nb_cells = []
    for c in cells_data:
        # Split source into list of strings with newlines for standard Jupyter formatting
        lines = [line + "\n" for line in c["source"].split("\n")]
        if lines:
            lines[-1] = lines[-1].rstrip("\n") # Last line without trailing \n
        if c["type"] == "markdown":
            nb_cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": lines
            })
        else:
            nb_cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": lines
            })
            
    notebook = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    
    out_path = Path(r"C:\Users\vanqu\Hoc_tap\DACN\FL_IoV_Benchmark.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
        
    print(f"[SUCCESS] Compiled {len(nb_cells)} cells into {out_path}")
    print(f"File size: {out_path.stat().st_size / 1024:.2f} KB")

if __name__ == "__main__":
    build_notebook()
