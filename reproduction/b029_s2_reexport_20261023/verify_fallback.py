"""B029 T128b confirmation: re-read only the pilot rows that were no-data, plus a regression sample, with the
fixed exporter, and compare with Earth Engine.

usage: verify_fallback.py MPC_PILOT_DIR EE_PILOT_DIR OUT_CSV
"""
import concurrent.futures as cf
import glob
import sys

import numpy as np
import pandas as pd

import mpc_export_s2_raw as x

MPC, EE, OUT = sys.argv[1:4]
B = x.BANDS
EEB = {"B01": "B1", "B02": "B2", "B03": "B3", "B04": "B4", "B05": "B5", "B06": "B6", "B07": "B7", "B08": "B8",
       "B8A": "B8A", "B09": "B9", "B11": "B11", "B12": "B12"}
m = pd.concat([pd.read_csv(f) for f in glob.glob(f"{MPC}/pixels/*.csv.gz")], ignore_index=True)
e = pd.concat([pd.read_csv(f) for f in glob.glob(f"{EE}/pixels/*.csv.gz")], ignore_index=True)
m["datatake"] = m.item_id.str.split("_").str[2]
e["datatake"] = e.sys_index.str[:15]

nodata = m[(m[B].fillna(0) == 0).all(axis=1)].assign(kind="was_no_data")
s2rp = m[(m.facility == "S2RP") & ~(m[B].fillna(0) == 0).all(axis=1)]
s2rp = s2rp.merge(e[["pixel_id", "datatake", "MGRS_TILE", "PROCESSING_BASELINE"]], left_on=["pixel_id", "datatake", "mgrs_tile"],
                  right_on=["pixel_id", "datatake", "MGRS_TILE"])
reg = s2rp[s2rp.PROCESSING_BASELINE >= 5.1].sample(40, random_state=0).assign(kind="regression_s2rp")
todo = pd.concat([nodata, reg[nodata.columns]], ignore_index=True)
print(f"re-reading {len(nodata)} former no-data rows + {len(reg)} regression rows", flush=True)

token = x.Token()
cache = {}


def versions_for(r):
    key = (r.pixel_id,)
    if key not in cache:
        cache[key] = x.search_bbox([r.query_lon - 1e-4, r.query_lat - 1e-4, r.query_lon + 1e-4, r.query_lat + 1e-4])
    # all versions of the acquisition, as the exporter sees them (no per-pixel footprint filter), so the
    # per-pixel fallback inside read_item is what gets exercised
    vs = [it for it in cache[key] if x.acquisition_key(it) == (r.datatake, r.mgrs_tile)]
    return sorted(vs, key=x.version_rank, reverse=True)


def one(r):
    vs = versions_for(r)
    if not vs:
        return dict(pixel_id=r.pixel_id, datatake=r.datatake, mgrs_tile=r.mgrs_tile, kind=r.kind, status="no_versions")
    row = x.read_item(vs[0], [(r.pixel_id, r.query_lon, r.query_lat)], vs[1:], token)[0]
    row.update(datatake=r.datatake, kind=r.kind, n_versions=len(vs), status="ok")
    return row


with cf.ThreadPoolExecutor(16) as ex:
    res = pd.DataFrame(list(ex.map(one, todo.itertuples())))
ej = e.rename(columns={v: f"ee_{v}" for v in EEB.values()} | {"SCL": "ee_SCL"})
res = res.merge(ej[["pixel_id", "datatake", "MGRS_TILE", "PROCESSING_BASELINE", "ee_SCL"] + [f"ee_{v}" for v in EEB.values()]],
                left_on=["pixel_id", "datatake", "mgrs_tile"], right_on=["pixel_id", "datatake", "MGRS_TILE"], how="left")
same = lambda u, v: (u == v) | (u.isna() & v.isna())
res["exact_vs_ee"] = np.column_stack([same(res[f"harmonized_{b}"], res[f"ee_{EEB[b]}"]).values for b in B]).all(axis=1)
res.to_csv(OUT, index=False)

nd = res[res.kind == "was_no_data"]
print("\n== former no-data rows:", len(nd))
print("   now have data:", int((~nd.no_data.astype(bool)).sum()), "| still no data:", int(nd.no_data.astype(bool).sum()),
      "| recovered via fallback:", int(nd.fallback_from_item_id.notna().sum()))
print("   source facility after fallback:", nd.loc[~nd.no_data.astype(bool), "facility"].value_counts().to_dict())
ok = nd[~nd.no_data.astype(bool) & nd.PROCESSING_BASELINE.notna()]
print("   with an EE row:", len(ok), "| exact vs EE:", int(ok.exact_vs_ee.sum()),
      "| exact where both S2RP/EE>=5.10:", int(ok[(ok.facility == "S2RP") & (ok.PROCESSING_BASELINE >= 5.1)].exact_vs_ee.sum()),
      "of", len(ok[(ok.facility == "S2RP") & (ok.PROCESSING_BASELINE >= 5.1)]))
still = nd[nd.no_data.astype(bool)]
print("   still-no-data rows that EE has values for:", int(still.ee_B2.notna().sum()), "of", len(still))
rg = res[res.kind == "regression_s2rp"]
print("\n== regression S2RP rows (EE >= 5.10):", len(rg), "| exact vs EE:", int(rg.exact_vs_ee.sum()))
