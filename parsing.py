import pandas as pd
from pathlib import Path
import glob
import os
from openpyxl import load_workbook
import csv
from typing import List, Literal

"""
Combine 20-reservoir cyanobacterial multiple feature excel files into single CSV

Two time-slice aggregation mode:
1. monthly_agg -> monthly mean/median
2. nearest_date -> slice on the densest feature, fill others with value of the nearest sampling period
"""

excel_folder = '/Users/JasL/Downloads/water-qual-code/cyano_dset'
#files = glob.glob(os.path.join('/Users/JasL/Downloads/water-qual-code/cyano_dset', '*.xlsx'))
out_csv = Path("reservoirs_final.csv")

mode: Literal["monthly_agg", "nearest_date"] = "monthly_agg"
agg_func = "mean" # only for monthly_agg ("mean", "median", "sum", "first")
fill_method = "nearest" # only for monthly_agg ("nearest", "ffill", "bfill")

res_abbrevs = ['BHR', 'BRR', 'BVR', 'CBR', 'CCK', 'CFK', 'CHL', 'CMR', 'CRR', 'EFR', 'GRR',
               'HTR', 'MNR', 'MSR', 'NRR', 'PRR', 'RRR', 'SRR', 'TAR', 'WFR']

def read_sheet(sheet_name: str, df: pd.DataFrame, file_path: Path): # Path object
    """
    Accepts df transformed excel feature file
    Try mutliple strategies to find site, date, val
    """

    og_cols = df.columns.tolist()
    df = df.copy()

    # TRY find site in col
    site_from_col = None

    #date_cols = [c for c in df.columns if any(k in str(c).lower() for k in {"date", "year", "monthyear"})]

    ######## This part is unsure #########
    if date_cols and len(date_cols) == 1:
        date_col = date_cols[0]
        # Assume all other columns are reservoirs
    
    reservoirs = [c for c in df.columns if c in res_abbrevs]
    
    if len(reservoirs) > 1:
        # Melt: turn columns into rows
        df = df.melt(id_vars=[date_col], value_vars=possible_reservoirs,
                        var_name="Site", value_name="Value")
        df = df.rename(columns={date_col: "Date"})
        df["Feature"] = sheet_name.strip()
        df["SourceFile"] = file_path.name
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date", "Value", "Site"])
        return df[["Site", "Date", "Value", "Feature", "SourceFile"]]
#########################

    # Long format
    site_candidates = [c for f in df.columns if str(c).lower() in {"reservoir", "res"}]
    if site_candidates:
        site_from_col = site_candidates[0]
    else:
        df['Site'] = sheet_name.strip() # what does 'Site' do?
        site_col = "Site"

def monthly_mode(long: pd.DataFrame) -> pd.DataFrame:
    long["YearMonth"] = long["Date"].dt.to_period("M").astype(str)
    agg = long.groupby(["Site", "YearMonth", "Feature"])["Value"].agg(AGG_FUNC).reset_index()
    wide = agg.pivot_table(
        index=["Site", "YearMonth"],
        columns="Feature",
        values="Value",
        aggfunc="first"
    ).reset_index()
    wide.columns.name = None
    return wide

def nearest_date_mode(long: pd.DataFrame):
    # Pick feature with most unique dates per site

    ## method used in data analysis, count the unique dates
    counts = long.groupby(["Site", "Feature"])["Date"].nunique().reset_index()
    master_feat_per_site = counts.loc[counts.groupby("Site")["Date"].idxmax()]["Feature"].to_dict()

    master_dfs = []
    for site, master_feat in master_feat_per_site.items():
        site_df = long[long["Site"] == site]
        master_dates = site_df[site_df["Feature"] == master_feat]["Date"].drop_duplicates().sort_values()
        timeline = pd.DataFrame({"Date": master_dates, "Site": site})

        for feat in site_df["Feature"].unique():
            feat_df = site_df[site_df["Feature"] == feat][["Date", "Value"]].set_index("Date")
            aligned = feat_df.reindex(master_dates)
            if FILL_METHOD == "nearest":
                aligned = aligned.interpolate(method="nearest")
            else:
                aligned = aligned.ffill().bfill()
            aligned = aligned.reset_index().rename(columns={"Value": feat})
            timeline = timeline.merge(aligned[["Date", feat]], on="Date", how="left")
        master_dfs.append(timeline)

    wide = pd.concat(master_dfs, ignore_index=True)
    wide = wide.sort_values(["Site", "Date"]).reset_index(drop=True)
    return wide    


# each excel file has multiple sheets, i think i need to iterate through those
def main():
    folder = excel_folder
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")

    excel_files = list(folder.glob("*.xlsx")) + list(folder.glob("*.xls"))
    if not excel_files:
        sys.exit(f"No Excel files in {folder}")

    print(f"Found {len(excel_files)} file(s) → reading all sheets...")

    long_dfs: List[pd.DataFrame] = []

    for file_path in tqdm(excel_files, desc="Files"):
        try:
            xl = pd.ExcelFile(file_path)
        except Exception as e:
            print(f"Cannot open {file_path.name}: {e}")
            continue

        for sheet_name in xl.sheet_names:
            try:
                df_sheet = xl.parse(sheet_name, engine="openpyxl")
                if df_sheet.empty:
                    continue
                long_df = read_sheet_flexible(sheet_name, df_sheet, file_path)
                if not long_df.empty:
                    long_dfs.append(long_df)
            except Exception as e:
                print(f"  Skipping sheet '{sheet_name}' in {file_path.name}: {e}")

        xl.close()

    if not long_dfs:
        sys.exit("No valid data found.")

    long = pd.concat(long_dfs, ignore_index=True)
    print(f"Total measurements: {len(long):,}")

    # Remove duplicates
    long = long.drop_duplicates(subset=["Site", "Date", "Feature", "Value"])

    # --- Choose mode ---
    if MODE == "monthly_agg":
        print("Aggregating by month...")
        wide = monthly_mode(long)
        time_col = "YearMonth"
    else:
        print("Slicing by nearest date...")
        wide = nearest_date_mode(long)
        time_col = "Date"

    # --- Final cleanup ---
    wide = wide.rename(columns=lambda x: str(x).strip().replace(" ", "_"))
    wide = wide.sort_values(["Site", time_col]).reset_index(drop=True)

    # --- Save ---
    wide.to_csv(OUT_CSV, index=False)
    print(f"\nSUCCESS → {OUT_CSV}")
    print(f"   Rows: {wide.shape[0]:,} | Columns: {wide.shape[1]:,}")
    print(f"   Sites: {wide['Site'].nunique()} | Time column: {time_col}")

if __name__ == "__main__":
    main()