import os
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from datasets.SequenceDatasets import dataset
from datasets.sequence_aug import *
from tqdm import tqdm

# ==================== 参数配置 ====================
signal_size = 1040  # 每个样本维度
num_classes = 12    # 正常 + 11种故障

# 工况映射：A/B/C/D → 0/1/2/3
load_map = {"A": 0, "B": 1, "C": 2, "D": 3}

# 故障类型映射（根据文件名生成 label）
fault_map = {
    "Normal": 0,
    "B_0007": 1, "B_0014": 2, "B_0021": 3, "B_0028": 4,
    "IR_0007": 5, "IR_0014": 6, "IR_0021": 7, "IR_0028": 8,
    "OR_Centered_0007": 9, "OR_Centered_0014": 10, "OR_Centered_0021": 11
}

# 所有工况下的文件列表（每个 load 对应一组文件）
dataname = {
    0: ["Normal_0.csv", 
        "mergeddata_B_0007_0.csv", "mergeddata_B_0014_0.csv", "mergeddata_B_0021_0.csv", "mergeddata_B_0028_0.csv",
        "mergeddata_IR_0007_0.csv", "mergeddata_IR_0014_0.csv", "mergeddata_IR_0021_0.csv", "mergeddata_IR_0028_0.csv",
        "mergeddata_OR_Centered_0007_0.csv", "mergeddata_OR_Centered_0014_0.csv", "mergeddata_OR_Centered_0021_0.csv"],
    1: ["Normal_1.csv", 
        "mergeddata_B_0007_1.csv", "mergeddata_B_0014_1.csv", "mergeddata_B_0021_1.csv", "mergeddata_B_0028_1.csv",
        "mergeddata_IR_0007_1.csv", "mergeddata_IR_0014_1.csv", "mergeddata_IR_0021_1.csv", "mergeddata_IR_0028_1.csv",
        "mergeddata_OR_Centered_0007_1.csv", "mergeddata_OR_Centered_0014_1.csv", "mergeddata_OR_Centered_0021_1.csv"],
    2: ["Normal_2.csv", 
        "mergeddata_B_0007_2.csv", "mergeddata_B_0014_2.csv", "mergeddata_B_0021_2.csv", "mergeddata_B_0028_2.csv",
        "mergeddata_IR_0007_2.csv", "mergeddata_IR_0014_2.csv", "mergeddata_IR_0021_2.csv", "mergeddata_IR_0028_2.csv",
        "mergeddata_OR_Centered_0007_2.csv", "mergeddata_OR_Centered_0014_2.csv", "mergeddata_OR_Centered_0021_2.csv"],
    3: ["Normal_3.csv", 
        "mergeddata_B_0007_3.csv", "mergeddata_B_0014_3.csv", "mergeddata_B_0021_3.csv", "mergeddata_B_0028_3.csv",
        "mergeddata_IR_0007_3.csv", "mergeddata_IR_0014_3.csv", "mergeddata_IR_0021_3.csv", "mergeddata_IR_0028_3.csv",
        "mergeddata_OR_Centered_0007_3.csv", "mergeddata_OR_Centered_0014_3.csv", "mergeddata_OR_Centered_0021_3.csv"]
}

def get_files(root, N):
    """
    加载指定工况 N 的所有数据
    """
    data = []
    lab = []
    folder_map = {0: "A", 1: "B", 2: "C", 3: "D"}
    
    for k in range(len(N)):
        load_idx = N[k]
        folder_name = folder_map[load_idx]
        
        for filename in tqdm(dataname[load_idx]):
            path1 = os.path.join(root, folder_name, filename)
            
            if not os.path.exists(path1):
                print(f"File not found: {path1}")
                continue
            
            # 提取 label
            base_name = os.path.basename(filename).replace(".csv", "")
            if base_name.startswith("Normal"):
                label = 0
            elif base_name.startswith("mergeddata_"):
                parts = base_name.split("_")
                if len(parts) < 4:
                    raise ValueError(f"Unexpected file format: {filename}")
                fault_type = "_".join(parts[1:-2])  # 处理 OR_Centered
                size = parts[-2]
                key = f"{fault_type}_{size}"
                if key not in fault_map:
                    raise KeyError(f"Unknown fault key: {key}")
                label = fault_map[key]
            else:
                raise ValueError(f"Unknown file format: {filename}")
            
            # 🚀 关键修改：直接读取为 float32 numpy array
            df = pd.read_csv(path1, header=0, dtype=np.float32)
            samples = df.values  # shape: (n_samples, 1040)
            for sample in samples:
                data.append(sample)  # np.ndarray
                lab.append(label)
    
    print(f">>> Loaded {len(data)} samples from load {N}")
    return [data, lab]

def data_load(filename, label):
    """
    加载单个CSV文件（已预处理，每行为一个样本）
    返回: data_list, label_list
    """
    df = pd.read_csv(filename, header=None)
    data = df.values.tolist()
    lab = [label] * len(data)
    return data, lab

# ========================================
# 主类：BearingDataset
# ========================================
class BearingDataset(object):
    num_classes = num_classes
    inputchannel = 1  # 假设输入为一维序列（尽管是特征向量）

    def __init__(self, data_dir, transfer_task, normlizetype="0-1"):
        self.data_dir = data_dir
        self.source_N = transfer_task[0]  # 源工况，如 [0]
        self.target_N = transfer_task[1]  # 目标工况，如 [1]
        self.normlizetype = normlizetype
        
        self.data_transforms = {
            'train': Compose([
                Reshape(),  # 将 [1040] -> [1, 1040]
                Normalize(self.normlizetype),
                Retype(),
            ]),
            'val': Compose([
                Reshape(),
                Normalize(self.normlizetype),
                Retype(),
            ])
        }

    def data_split(self, transfer_learning=True):
        if transfer_learning:
            # 源域训练/验证
            list_data = get_files(self.data_dir, self.source_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            train_pd, val_pd = train_test_split(data_pd, test_size=0.2, random_state=40, stratify=data_pd["label"])
            source_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            source_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])

            # 目标域训练/验证
            list_data = get_files(self.data_dir, self.target_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            train_pd, val_pd = train_test_split(data_pd, test_size=0.2, random_state=40, stratify=data_pd["label"])
            target_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            target_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])

            return source_train, source_val, target_train, target_val
        else:
            # 源域训练/验证
            list_data = get_files(self.data_dir, self.source_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            train_pd, val_pd = train_test_split(data_pd, test_size=0.2, random_state=40, stratify=data_pd["label"])
            source_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            source_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])

            # 目标域仅作为测试
            list_data = get_files(self.data_dir, self.target_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            target_val = dataset(list_data=data_pd, transform=self.data_transforms['val'])

            return source_train, source_val, target_val