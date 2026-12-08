"""T131c: explain the pixel-item pairs missing from the full PlanetScope run (quota-free, read-only on the run).

Usage: audit_planetscope_missing.py FULL_DIR [--plan-name plan_mp.json]

For every order: items ordered (plan) vs items delivered (SR files in the order zip). For every missing (pixel, item)
pair in pairs_missing.csv: its order(s) and the reason
  not_delivered    no SR clip for the item in the order zip; split by order state (partial / success) and by whether
                   the zip holds anything else for the item (metadata only) or nothing at all
  no_data_at_pixel the item was delivered for the order AOI but has no valid data at this pixel (strip edge / clip)
Writes FULL_DIR/missing_audit/{orders_partial.csv, partial_missing_items.csv, partial_missing_pixel_items.csv,
pairs_missing_reasons.csv, summary.json}.
"""
import argparse, collections, glob, json, os, zipfile
import pandas as pd


def delivered_items(zpath):
    """-> (items with an SR clip, items with any file in the zip)"""
    with zipfile.ZipFile(zpath) as z:
        names = [os.path.basename(n) for n in z.namelist()]
    sr = {n.split("_3B_")[0] for n in names if "_SR" in n and n.endswith(".tif")}
    anyf = {n.split("_3B_")[0].replace("_metadata.json", "") for n in names if n[:8].isdigit()}
    return sr, anyf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("full")
    ap.add_argument("--plan-name", default="plan_mp.json")
    a = ap.parse_args()
    out = f"{a.full}/missing_audit"
    os.makedirs(out, exist_ok=True)
    plan = json.load(open(f"{a.full}/{a.plan_name}"))
    recs = {r["name"]: r for r in (json.load(open(f)) for f in glob.glob(f"{a.full}/orders/*.json"))}
    miss = pd.read_csv(f"{a.full}/pairs_missing.csv")
    pair_orders = collections.defaultdict(list)
    partial_rows, item_rows, deliv = [], [], {}
    for o in plan["orders"]:
        name, pixels, items = o["name"], o["pixels"], o["item_ids"]
        got, got_any = delivered_items(f"{a.full}/zips/{name}.zip")
        deliv[name] = (got, got_any)
        for p in pixels:
            pair_orders[p].append(name)
        r = recs[name]
        if r["state"] != "success":
            lost = sorted(set(items) - got)
            item_rows += [dict(order=name, item_id=i, files_in_zip=i in got_any) for i in lost]
            partial_rows.append(dict(order=name, order_id=r["order_id"], state=r["state"], n_items=len(items),
                                     sr_files=r["sr_files"], items_not_delivered=len(lost), n_pixels=len(pixels),
                                     last_message=r.get("last_message")))
    pd.DataFrame(partial_rows).to_csv(f"{out}/orders_partial.csv", index=False)
    pi = pd.DataFrame(item_rows, columns=["order", "item_id", "files_in_zip"])
    pi.to_csv(f"{out}/partial_missing_items.csv", index=False)
    lost_items = set(pi.item_id)
    plan_items = {}
    for o in plan["orders"]:
        for i in o["item_ids"]:
            plan_items.setdefault(i, set()).add(o["name"])

    def reason(p, i):
        os_ = [n for n in pair_orders.get(p, []) if n in plan_items.get(i, ())]
        if not os_:
            return "not_in_plan", ""
        if any(i in deliv[n][0] for n in os_):
            return "no_data_at_pixel", ";".join(os_)
        st = "partial" if any(recs[n]["state"] != "success" for n in os_) else "success"
        what = "metadata_only" if any(i in deliv[n][1] for n in os_) else "absent"
        return f"not_delivered_{st}_order_{what}", ";".join(os_)

    rr = [reason(p, i) for p, i in zip(miss.pixel_id, miss.item_id)]
    miss["reason"], miss["orders"] = [r[0] for r in rr], [r[1] for r in rr]
    miss.to_csv(f"{out}/pairs_missing_reasons.csv", index=False)
    nd = miss[miss.reason.str.startswith("not_delivered")]
    nd.to_csv(f"{out}/partial_missing_pixel_items.csv", index=False)
    summ = dict(pairs_missing=len(miss), by_reason=miss.reason.value_counts().to_dict(),
                partial_orders=partial_rows, items_not_delivered=len(lost_items),
                not_delivered_pixel_items=len(nd), not_delivered_pixels=int(nd.pixel_id.nunique()),
                not_delivered_items=int(nd.item_id.nunique()),
                not_delivered_by_order=nd.orders.value_counts().to_dict(),
                pixels_with_missing_pairs=int(miss.pixel_id.nunique()),
                missing_pairs_per_pixel=miss.groupby("pixel_id").size().describe().round(1).to_dict())
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
