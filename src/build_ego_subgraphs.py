"""
src/build_ego_subgraphs.py
Rebuilds artifacts/ego_subgraphs.json with real 2-hop directed ego subgraphs
for all AUTO_HOLD and HITL_REVIEW accounts present in scored_test_alerts.parquet.
"""

import json
from pathlib import Path
import networkx as nx
import pandas as pd


def resolve_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "artifacts").exists():
        return cwd
    if (cwd.parent / "artifacts").exists():
        return cwd.parent
    return Path(r"D:/OneDrive/MS AAI/Mule Project")


def find_transactions_file(root: Path) -> Path:
    candidates = [
        root / "data" / "transactions.parquet",
        root / "data" / "synthetic_transactions.parquet",
        root / "data" / "transactions.csv",
        root / "data" / "raw" / "transactions.parquet",
        root / "data" / "raw" / "transactions.csv",
        root / "artifacts" / "transactions.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p
    # Fallback: search for any parquet/csv with 'tx' in the name
    for ext in ("*.parquet", "*.csv"):
        for p in root.rglob(ext):
            if "scored_test_alerts" in p.name:
                continue
            if "trans" in p.name.lower() or "tx" in p.name.lower():
                return p
    raise FileNotFoundError(
        "Could not locate raw transactions file (parquet/csv). "
        "Please pass the exact path inside find_transactions_file()."
    )


def find_accounts_file(root: Path) -> Path | None:
    for ext in ("*.parquet", "*.csv"):
        for p in root.rglob(ext):
            if "account" in p.name.lower():
                return p
    return None


def load_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def main():
    root = resolve_project_root()
    art_dir = root / "artifacts"
    alerts_path = art_dir / "scored_test_alerts.parquet"
    if not alerts_path.exists():
        raise FileNotFoundError(f"Missing {alerts_path}. Run Week 3 first.")

    alerts_df = pd.read_parquet(alerts_path)
    tx_path = find_transactions_file(root)
    print(f"Loading transactions from: {tx_path}")
    tx_df = load_table(tx_path)

    # Optional account metadata lookup
    acc_meta = {}
    acc_path = find_accounts_file(root)
    if acc_path is not None:
        print(f"Loading account metadata from: {acc_path}")
        acc_df = load_table(acc_path)
        id_col = next((c for c in ("account_id", "id", "acc_id") if c in acc_df.columns), None)
        if id_col:
            for row in acc_df.to_dict(orient="records"):
                acc_meta[str(row[id_col])] = row

    # Build full directed transaction graph (use undirected view for 2-hop ego discovery)
    G_dir = nx.DiGraph()
    for r in tx_df.itertuples(index=False):
        src = str(getattr(r, "src_account"))
        dst = str(getattr(r, "dst_account"))
        amt = float(getattr(r, "amount_inr", 0.0))
        rail = str(getattr(r, "payment_rail", "UPI"))
        is_fraud = int(getattr(r, "is_fraud", 0))
        if G_dir.has_edge(src, dst):
            G_dir[src][dst]["amount_inr"] += amt
            G_dir[src][dst]["is_fraud"] = max(G_dir[src][dst]["is_fraud"], is_fraud)
        else:
            G_dir.add_edge(src, dst, amount_inr=amt, rail=rail, is_fraud=is_fraud)

    G_undir = G_dir.to_undirected()

    # Collect target accounts from AUTO_HOLD and HITL_REVIEW (plus top alerts)
    target_alerts = alerts_df[alerts_df["governance_queue"].isin(["AUTO_HOLD", "HITL_REVIEW"])]
    target_accounts = sorted(
        set(target_alerts["src_account"].astype(str)).union(
            set(target_alerts["dst_account"].astype(str))
        )
    )
    print(f"Building 2-hop ego subgraphs for {len(target_accounts)} accounts...")

    subgraphs = {}
    MAX_NODES_PER_SUBGRAPH = 28  # keeps Plotly legible and JSON compact

    for acc in target_accounts:
        if acc not in G_undir:
            continue

        ego_u = nx.ego_graph(G_undir, acc, radius=2)
        nodes_list = list(ego_u.nodes())

        # If a hub node explodes, prioritize the focal node + highest-weight fraud/recent neighbors
        if len(nodes_list) > MAX_NODES_PER_SUBGRAPH:
            ego_1 = set(nx.ego_graph(G_undir, acc, radius=1).nodes())
            remaining = [n for n in nodes_list if n not in ego_1]
            # Sort by degree within ego graph
            remaining.sort(key=lambda n: ego_u.degree(n), reverse=True)
            keep = set([acc]) | set(list(ego_1)[:15]) | set(remaining[: max(0, MAX_NODES_PER_SUBGRAPH - 16)])
            ego_u = ego_u.subgraph(keep)

        sub_dir = G_dir.subgraph(ego_u.nodes())

        nodes_json = []
        for n in sub_dir.nodes():
            meta = acc_meta.get(n, {})
            nodes_json.append(
                {
                    "id": n,
                    "archetype": str(meta.get("archetype", "RETAIL_NORMAL")),
                    "bank_code": str(meta.get("bank_code", "SBI")),
                    "kyc_tier": str(meta.get("kyc_tier", "UNKNOWN")),
                    "vintage_days": int(meta.get("vintage_days", 0)) if pd.notna(meta.get("vintage_days", 0)) else 0,
                    "device_id": str(meta.get("device_id", "N/A")),
                }
            )

        edges_json = []
        for u, v, d in sub_dir.edges(data=True):
            edges_json.append(
                {
                    "source": u,
                    "target": v,
                    "amount_inr": round(float(d.get("amount_inr", 0.0)), 2),
                    "rail": str(d.get("rail", "UPI")),
                    "is_fraud": int(d.get("is_fraud", 0)),
                }
            )

        subgraphs[acc] = {"nodes": nodes_json, "edges": edges_json}

    out_path = art_dir / "ego_subgraphs.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(subgraphs, f)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Done! Saved {len(subgraphs)} subgraphs to {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()