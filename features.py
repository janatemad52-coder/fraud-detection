import numpy as np

def add_features(data):
    data = data.copy()
    data["Hour"] = (data["Time"] // 3600) % 24
    data["Amount_log"] = np.log1p(data["Amount"])
    return data.drop(columns=["Time", "Amount"])
