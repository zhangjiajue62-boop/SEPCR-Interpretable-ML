"""City typology, independent of the five SEPCR outcome levels."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits

from efficiency import YEARS

INDICATORS = ["ISA", "PGDP", "ECI", "NHWTC"]
REGIONS = {
    "East": [11, 12, 13, 31, 32, 33, 35, 37, 44, 46],
    "Central": [14, 34, 36, 41, 42, 43],
    "West": [15, 45, 50, 51, 52, 53, 54, 61, 62, 63, 64, 65],
    "Northeast": [21, 22, 23],
}


def regions(ids):
    lookup = {code: area for area, codes in REGIONS.items() for code in codes}
    names = (ids // 10000).map(lookup)
    if names.isna().any():
        raise ValueError("Use six-digit Chinese administrative city codes.")
    return names


def city_types(path, ids, out):
    data = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    data.columns = data.columns.map(lambda col: str(col).strip())
    data = data.rename(
        columns={
            "地区代码": "id",
            "城市代码": "id",
            "年份": "year",
            "产业结构高级化": "ISA",
            "人均地区生产总值(元)": "PGDP",
            "能源消费强度": "ECI",
            "生活垃圾-无害化处理能力_吨/日": "NHWTC",
        }
    )
    if not {"id", *INDICATORS}.issubset(data) or not data.columns.is_unique:
        raise ValueError("CART needs unique id, ISA, PGDP, ECI and NHWTC columns.")
    data["id"] = pd.to_numeric(data.id, errors="raise")
    if data.id.isna().any() or set(data.id) != set(ids):
        raise ValueError("CART indicators must cover the same cities as the study panel.")
    x = data[INDICATORS].astype(float)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Missing or non-finite CART indicators.")
    if "year" in data:
        data["year"] = pd.to_numeric(data.year, errors="raise")
    if "year" not in data and data.id.is_unique:
        x = x.set_index(data.id).sort_index()
    else:
        if (
            "year" not in data
            or set(data.year) != set(YEARS)
            or len(data) != len(set(ids)) * len(YEARS)
            or data.duplicated(["id", "year"]).any()
        ):
            raise ValueError("Expected a complete panel or one weighted row per city.")
        x = x.mul(data.year - 2007, axis=0).groupby(data.id).sum() / sum(range(1, 16))
    if "Cluster" in data and data.Cluster.notna().any():
        cluster = data.Cluster.astype("string").str.strip()
        if cluster.isna().any() or cluster.eq("").any() or cluster.groupby(data.id).nunique().max() != 1:
            raise ValueError("Each city requires one initial cluster.")
        labels = cluster.groupby(data.id).first().loc[x.index].to_numpy(str)
    else:
        with threadpool_limits(limits=1):
            labels = KMeans(n_clusters=5, n_init=50, random_state=66).fit_predict(
                StandardScaler().fit_transform(x)
            )
    if len(np.unique(labels)) != 5:
        raise ValueError("CART requires five initial clusters.")
    tree = DecisionTreeClassifier(
        criterion="gini", max_depth=3, min_samples_split=2, min_samples_leaf=2, random_state=66
    ).fit(x, labels)
    leaf = tree.apply(x)
    groups = x.assign(cluster=labels, node=leaf, city_type=np.unique(leaf, return_inverse=True)[1] + 1)
    groups.to_csv(out / "city_types.csv", index_label="id")
    # Report actual member counts, including zero-count classes at each node.
    path_matrix = tree.decision_path(x)
    counts = path_matrix.T @ (np.asarray(labels)[:, None] == tree.classes_[None, :]).astype(int)
    nodes = pd.DataFrame(counts, columns=[f"cluster_{k}" for k in tree.classes_])
    nodes["samples"] = tree.tree_.n_node_samples
    nodes["gini"] = tree.tree_.impurity
    nodes["left"] = tree.tree_.children_left
    nodes["right"] = tree.tree_.children_right
    nodes["city_type"] = groups.groupby("node").city_type.first().reindex(nodes.index).astype("Int64")
    nodes.to_csv(out / "cart_nodes.csv", index_label="node")
    (out / "tree.txt").write_text(
        export_text(tree, feature_names=INDICATORS, decimals=8), encoding="utf-8"
    )
    return ids.map(groups.city_type)
