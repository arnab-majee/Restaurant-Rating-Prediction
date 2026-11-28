import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.decomposition import TruncatedSVD  # pyright: ignore[reportMissingModuleSource]
from sklearn.feature_extraction.text import TfidfVectorizer  # pyright: ignore[reportMissingModuleSource]
from sklearn.model_selection import train_test_split  # pyright: ignore[reportMissingModuleSource]
from sklearn.neighbors import BallTree  # pyright: ignore[reportMissingModuleSource]

BASE_DIR = Path(__file__).resolve().parent

COUNTRY_NAMES = {
    1: "India",
    14: "Australia",
    30: "Brazil",
    37: "Canada",
    94: "Indonesia",
    148: "New Zealand",
    162: "Philippines",
    166: "Qatar",
    184: "Singapore",
    189: "South Africa",
    191: "Sri Lanka",
    208: "Turkey",
    214: "United Arab Emirates",
    215: "United Kingdom",
    216: "United States",
}

CURRENCY_DISPLAY = {
    "Botswana Pula(P)": "Botswana Pula (P)",
    "Brazilian Real(R$)": "Brazilian Real (R$)",
    "Dollar($)": "US / Intl Dollar ($)",
    "Emirati Diram(AED)": "Emirati Dirham (AED)",
    "Indian Rupees(Rs.)": "Indian Rupees (Rs.)",
    "Indonesian Rupiah(IDR)": "Indonesian Rupiah (IDR)",
    "NewZealand($)": "New Zealand Dollar ($)",
    "Pounds(\ufffd\ufffd)": "British Pounds (£)",
    "Qatari Rial(QR)": "Qatari Rial (QR)",
    "Rand(R)": "South African Rand (R)",
    "Sri Lankan Rupee(LKR)": "Sri Lankan Rupee (LKR)",
    "Turkish Lira(TL)": "Turkish Lira (TL)",
}

CURRENCY_TO_USD = {
    "Indian Rupees(Rs.)": 1 / 65.0,
    "Dollar($)": 1.0,
    "Emirati Diram(AED)": 1 / 3.67,
    "Rand(R)": 1 / 13.0,
    "Brazilian Real(R$)": 1 / 3.2,
    "NewZealand($)": 0.70,
    "Turkish Lira(TL)": 1 / 3.6,
    "Botswana Pula(P)": 1 / 10.5,
    "Indonesian Rupiah(IDR)": 1 / 13300.0,
    "Qatari Rial(QR)": 1 / 3.64,
    "Sri Lankan Rupee(LKR)": 1 / 150.0,
}

# Clean UI display labels for dataset cities with encoding artifacts
CITY_DISPLAY_MAP = {
    "Bras\ufffd_lia": "Brasília",
    "S\ufffd\ufffdo Paulo": "São Paulo",
    "\ufffd\ufffdstanbul": "İstanbul",
}

# Actual evaluation metrics observed in res.ipynb (Cells 49 & 51)
MODEL_BENCHMARKS = [
    {"Model": "CatBoost Regressor", "MAE": 0.2107, "RMSE": 0.2791, "R2": 0.7481},
    {"Model": "Random Forest Regressor", "MAE": 0.2132, "RMSE": 0.2845, "R2": 0.7383},
    {"Model": "Extra Trees Regressor", "MAE": 0.2149, "RMSE": 0.2867, "R2": 0.7342},
    {"Model": "Decision Tree Regressor", "MAE": 0.2698, "RMSE": 0.3669, "R2": 0.5647},
    {"Model": "Linear Regression", "MAE": 0.3405, "RMSE": 0.4259, "R2": 0.4136},
]

ADDRESS_KEYWORDS = [
    "mall", "hotel", "market", "sector", "plaza", "complex",
    "road", "marg", "floor", "ground", "phase", "nagar",
]

DROP_STR_COLS = [
    "chain_name",
    "exact_name",
    "locality",
    "city_cuisine",
    "locality_price",
    "cuisines_text",
    "restaurant_name_text",
    "address_text",
]


def clean_chain_name(name: str) -> str:
    s = str(name).lower().strip()
    s = re.split(r"\s+[-|@]\s+", s)[0]
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def build_base_features(df_rows: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df_rows.index)

    out["has_table_booking"] = (df_rows["Has Table booking"] == "Yes").astype(int)
    out["has_online_delivery"] = (df_rows["Has Online delivery"] == "Yes").astype(int)
    out["is_delivering_now"] = (df_rows["Is delivering now"] == "Yes").astype(int)

    rid = df_rows["Restaurant ID"].astype(float)
    out["restaurant_id"] = rid
    out["log_restaurant_id"] = np.log1p(rid)
    out["id_digits"] = np.floor(np.log10(np.maximum(rid, 1))).astype(int) + 1

    votes = df_rows["Votes"].astype(float)
    out["votes"] = votes
    out["log_votes"] = np.log1p(votes)
    out["sqrt_votes"] = np.sqrt(votes)

    out["price_range"] = df_rows["Price range"].astype(float)
    cost = df_rows["Average Cost for two"].astype(float)
    out["raw_cost"] = cost
    out["is_zero_cost"] = (cost == 0).astype(int)

    curr_series = df_rows["Currency"].astype(str)
    usd_rate = curr_series.map(CURRENCY_TO_USD).fillna(
        curr_series.apply(lambda c: 1.25 if "Pound" in c else 1.0)
    )
    cost_usd = np.where(cost > 0, cost * usd_rate, np.nan)
    out["cost_usd"] = cost_usd
    out["log_cost_usd"] = np.log1p(np.maximum(cost_usd, 0))
    out["votes_per_cost_usd"] = out["log_votes"] / (out["log_cost_usd"].fillna(2.5) + 0.5)
    out["votes_x_price"] = out["log_votes"] * out["price_range"]

    cuisines_str = df_rows["Cuisines"].fillna("Unknown").astype(str)
    cuisine_lists = cuisines_str.apply(lambda s: [c.strip() for c in s.split(",") if c.strip()])
    out["num_cuisines"] = cuisine_lists.apply(len)
    out["primary_cuisine"] = cuisine_lists.apply(lambda lst: lst[0] if len(lst) > 0 else "Unknown")
    out["secondary_cuisine"] = cuisine_lists.apply(lambda lst: lst[1] if len(lst) > 1 else "None")
    out["cuisines_text"] = cuisines_str

    names = df_rows["Restaurant Name"].fillna("").astype(str)
    out["exact_name"] = names.str.lower().str.strip()
    out["chain_name"] = names.apply(clean_chain_name)
    out["name_len"] = names.str.len()
    out["name_word_count"] = names.str.split().str.len()
    out["restaurant_name_text"] = names

    addr = df_rows["Address"].fillna("").astype(str)
    addr_lower = addr.str.lower()
    out["addr_len"] = addr.str.len()
    for kw in ADDRESS_KEYWORDS:
        out[f"addr_has_{kw}"] = addr_lower.str.contains(kw, regex=False).astype(int)
    out["address_text"] = addr

    out["country_code"] = df_rows["Country Code"].astype(str)
    out["city"] = df_rows["City"].fillna("Unknown").astype(str)
    out["locality"] = df_rows["Locality"].fillna("Unknown").astype(str)
    out["currency"] = curr_series
    out["city_cuisine"] = out["city"] + "__" + out["primary_cuisine"]
    out["locality_price"] = out["locality"] + "__" + out["price_range"].astype(int).astype(str)

    lon = df_rows["Longitude"].astype(float).copy()
    lat = df_rows["Latitude"].astype(float).copy()
    missing_geo = (lon == 0) | (lat == 0) | lon.isna() | lat.isna()
    out["missing_geo"] = missing_geo.astype(int)
    lon[missing_geo] = np.nan
    lat[missing_geo] = np.nan
    out["longitude"] = lon
    out["latitude"] = lat

    return out


class RestaurantRatingPipeline:
    """Reproduces the exact feature engineering & CatBoost inference pipeline from res.ipynb."""

    def __init__(self, base_dir: Path = BASE_DIR):
        self.base_dir = Path(base_dir)

        # Load saved CatBoost model & feature metadata
        self.model = CatBoostRegressor()
        self.model.load_model(str(self.base_dir / "restaurant_rating_catboost.cbm"))
        self.feature_names = list(joblib.load(self.base_dir / "catboost_features.pkl"))
        self.cat_features = list(joblib.load(self.base_dir / "catboost_categorical_features.pkl"))

        # Load clean dataset (matching res.ipynb Cell 17-35) to fit training-fold lookups
        data_path = self.base_dir / "restaurant_clean.csv"
        if not data_path.exists():
            data_path = self.base_dir / "Dataset .csv"
        df = pd.read_csv(data_path)
        df = df.drop_duplicates().copy()
        df["Cuisines"] = df["Cuisines"].fillna("Unknown")
        df.columns = df.columns.str.strip()
        df["Aggregate rating"] = pd.to_numeric(df["Aggregate rating"], errors="coerce")
        df = df[df["Aggregate rating"].between(0, 5)].reset_index(drop=True)

        rating_df = df[df["Aggregate rating"] > 0].copy().reset_index(drop=True)
        self.rating_df = rating_df

        X_all = build_base_features(rating_df)
        y_all = rating_df["Aggregate rating"].values

        idx_all = np.arange(len(rating_df))
        tr_idx, _ = train_test_split(idx_all, test_size=0.2, random_state=42)
        train_df = X_all.iloc[tr_idx].copy()
        y_train = y_all[tr_idx]

        # 1. Geo medians & city centers (fit on train_df only)
        self.geo_stats = {}
        for col in ["longitude", "latitude"]:
            city_med = train_df.groupby("city")[col].median()
            ctry_med = train_df.groupby("country_code")[col].median()
            overall_med = float(train_df[col].median())
            self.geo_stats[col] = (city_med, ctry_med, overall_med)

            train_df[col] = train_df[col].fillna(train_df["city"].map(city_med))
            train_df[col] = train_df[col].fillna(train_df["country_code"].map(ctry_med))
            train_df[col] = train_df[col].fillna(overall_med)

        self.city_center_lon = train_df.groupby("city")["longitude"].median()
        self.city_center_lat = train_df.groupby("city")["latitude"].median()
        self.fallback_lon = float(train_df["longitude"].median())
        self.fallback_lat = float(train_df["latitude"].median())

        # 2. Frequency counts & group stats (fit on train_df only)
        self.count_maps = {}
        for col in ["chain_name", "exact_name", "city", "locality", "primary_cuisine"]:
            self.count_maps[col] = train_df[col].value_counts()

        self.global_votes_mean = float(train_df["log_votes"].mean())
        self.global_cost_med = float(train_df["log_cost_usd"].median())
        self.global_id_med = float(train_df["log_restaurant_id"].median())

        self.group_stats = {}
        for grp in ["city", "country_code", "locality", "primary_cuisine", "chain_name"]:
            self.group_stats[grp] = {
                "votes_mean": train_df.groupby(grp)["log_votes"].mean(),
                "votes_std": train_df.groupby(grp)["log_votes"].std().fillna(1.0).replace(0, 1.0),
                "cost_med": train_df.groupby(grp)["log_cost_usd"].median(),
                "id_med": train_df.groupby(grp)["log_restaurant_id"].median(),
            }

        # 3. BallTree for spatial KNN features
        train_coords = np.radians(train_df[["latitude", "longitude"]].values)
        self.ball_tree = BallTree(train_coords, metric="haversine")
        self.y_train = y_train
        self.tr_votes = train_df["log_votes"].values
        self.tr_cost = train_df["log_cost_usd"].fillna(self.global_cost_med).values

        # 4. Target encoding lookup tables (full train_df stats, matching test-time encoding)
        self.global_rating_mean = float(y_train.mean())
        encoding_list = [
            ("chain_name", 2.0),
            ("chain_name", 10.0),
            ("exact_name", 2.0),
            ("city", 5.0),
            ("locality", 5.0),
            ("primary_cuisine", 5.0),
            ("country_code", 5.0),
            ("city_cuisine", 5.0),
            ("locality_price", 5.0),
        ]
        self.te_maps = {}
        for col, smooth in encoding_list:
            full_df = pd.DataFrame({"cat": train_df[col].values, "target": y_train})
            stats = full_df.groupby("cat")["target"].agg(["count", "mean"])
            smoothed = (stats["count"] * stats["mean"] + smooth * self.global_rating_mean) / (
                stats["count"] + smooth
            )
            self.te_maps[f"te_{col}_s{int(smooth)}"] = smoothed

        # 5. TF-IDF + TruncatedSVD transformers
        self.text_models = {}
        for text_col, n_comp in [("cuisines_text", 12), ("address_text", 8), ("restaurant_name_text", 8)]:
            tfidf = TfidfVectorizer(max_features=300)
            tr_tfidf = tfidf.fit_transform(train_df[text_col])
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            svd.fit(tr_tfidf)
            self.text_models[text_col] = (tfidf, svd, n_comp)

        # 6. UI reference metadata (valid coordinates, typical restaurant IDs, dropdown lists)
        valid_geo = rating_df[(rating_df["Longitude"] != 0) & (rating_df["Latitude"] != 0)]
        self.loc_coords = valid_geo.groupby(["Country Code", "City", "Locality"])[["Longitude", "Latitude"]].median()
        self.city_coords = valid_geo.groupby(["Country Code", "City"])[["Longitude", "Latitude"]].median()
        self.ctry_coords = valid_geo.groupby("Country Code")[["Longitude", "Latitude"]].median()

        self.city_rid_med = rating_df.groupby(["Country Code", "City"])["Restaurant ID"].median()
        self.ctry_rid_med = rating_df.groupby("Country Code")["Restaurant ID"].median()
        self.global_rid_med = float(rating_df["Restaurant ID"].median())

        self.country_currency = (
            rating_df.groupby("Country Code")["Currency"]
            .agg(lambda s: s.mode().iloc[0])
            .to_dict()
        )
        self.cities_by_country = {
            int(cc): sorted(grp["City"].unique().tolist())
            for cc, grp in rating_df.groupby("Country Code")
        }
        self.localities_by_city = {
            (int(cc), city): sorted(grp["Locality"].unique().tolist())
            for (cc, city), grp in rating_df.groupby(["Country Code", "City"])
        }
        self.all_cuisines = sorted(
            {
                c.strip()
                for s in rating_df["Cuisines"].dropna().astype(str)
                for c in s.split(",")
                if c.strip() and c.strip() != "Unknown"
            }
        )
        self.all_currencies = sorted(rating_df["Currency"].unique().tolist())

    def transform_dataframe(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Transform raw restaurant rows into the exact 135-feature matrix expected by CatBoost."""
        df_feat = build_base_features(raw_df)

        extra_cols = {}

        # Part 5: Impute coordinates and city center distance
        for col in ["longitude", "latitude"]:
            city_med, ctry_med, overall_med = self.geo_stats[col]
            df_feat[col] = df_feat[col].fillna(df_feat["city"].map(city_med))
            df_feat[col] = df_feat[col].fillna(df_feat["country_code"].map(ctry_med))
            df_feat[col] = df_feat[col].fillna(overall_med)

        clon = df_feat["city"].map(self.city_center_lon).fillna(self.fallback_lon)
        clat = df_feat["city"].map(self.city_center_lat).fillna(self.fallback_lat)
        extra_cols["dist_city_center"] = np.sqrt(
            (df_feat["longitude"] - clon) ** 2 + (df_feat["latitude"] - clat) ** 2
        )

        # Part 6: Frequency counts & group-relative features
        for col, counts in self.count_maps.items():
            extra_cols[f"{col}_count"] = df_feat[col].map(counts).fillna(0)
        extra_cols["is_chain"] = (extra_cols["chain_name_count"] >= 2).astype(int)

        for grp, stats in self.group_stats.items():
            v_mean = df_feat[grp].map(stats["votes_mean"]).fillna(self.global_votes_mean)
            v_std = df_feat[grp].map(stats["votes_std"]).fillna(1.0)
            c_med = df_feat[grp].map(stats["cost_med"]).fillna(self.global_cost_med)
            id_med = df_feat[grp].map(stats["id_med"]).fillna(self.global_id_med)

            extra_cols[f"log_votes_diff_{grp}"] = df_feat["log_votes"] - v_mean
            extra_cols[f"log_votes_z_{grp}"] = (df_feat["log_votes"] - v_mean) / v_std
            extra_cols[f"log_cost_diff_{grp}"] = df_feat["log_cost_usd"].fillna(c_med) - c_med
            extra_cols[f"log_id_diff_{grp}"] = df_feat["log_restaurant_id"] - id_med

        # Part 7: Spatial KNN features
        coords = np.radians(df_feat[["latitude", "longitude"]].values)
        dists, idxs = self.ball_tree.query(coords, k=30)
        dists_km = dists * 6371.0

        for k in [3, 5, 15, 30]:
            nb_ratings = self.y_train[idxs[:, :k]]
            nb_dists = dists_km[:, :k]
            weights = 1.0 / (nb_dists + 0.05)

            extra_cols[f"knn_{k}_rating_mean"] = nb_ratings.mean(axis=1)
            extra_cols[f"knn_{k}_rating_std"] = nb_ratings.std(axis=1)
            extra_cols[f"knn_{k}_rating_wmean"] = np.average(nb_ratings, axis=1, weights=weights)
            knn_votes_mean = self.tr_votes[idxs[:, :k]].mean(axis=1)
            extra_cols[f"knn_{k}_votes_mean"] = knn_votes_mean
            extra_cols[f"knn_{k}_votes_diff"] = df_feat["log_votes"].values - knn_votes_mean
            extra_cols[f"knn_{k}_cost_mean"] = self.tr_cost[idxs[:, :k]].mean(axis=1)
            extra_cols[f"knn_{k}_dist_mean"] = nb_dists.mean(axis=1)

        extra_cols["knn_1_dist"] = dists_km[:, 0]
        extra_cols["neighbors_within_500m"] = (dists_km <= 0.5).sum(axis=1)
        extra_cols["neighbors_within_2km"] = (dists_km <= 2.0).sum(axis=1)

        # Part 8: Target encoding & TF-IDF/SVD
        for cname, mapping in self.te_maps.items():
            col_name = "_".join(cname.split("_")[1:-1])
            extra_cols[cname] = df_feat[col_name].map(mapping).fillna(self.global_rating_mean).values

        for text_col, (tfidf, svd, n_comp) in self.text_models.items():
            mat = tfidf.transform(df_feat[text_col])
            svd_vals = svd.transform(mat)
            for i in range(n_comp):
                extra_cols[f"{text_col}_svd_{i}"] = svd_vals[:, i]

        df_feat = pd.concat([df_feat, pd.DataFrame(extra_cols, index=df_feat.index)], axis=1)

        # Prepare exact CatBoost columns in saved order
        df_cb = df_feat.drop(columns=DROP_STR_COLS, errors="ignore").copy()
        for col in self.cat_features:
            df_cb[col] = df_cb[col].fillna("Unknown").astype(str)

        return df_cb.reindex(columns=self.feature_names)

    def resolve_location_defaults(self, country_code: int, city: str, locality: str):
        """Look up median coordinates and Restaurant ID for the chosen location."""
        if (country_code, city, locality) in self.loc_coords.index:
            lon, lat = self.loc_coords.loc[(country_code, city, locality)]
        elif (country_code, city) in self.city_coords.index:
            lon, lat = self.city_coords.loc[(country_code, city)]
        elif country_code in self.ctry_coords.index:
            lon, lat = self.ctry_coords.loc[country_code]
        else:
            lon, lat = 0.0, 0.0

        if (country_code, city) in self.city_rid_med.index:
            rid = float(self.city_rid_med.loc[(country_code, city)])
        elif country_code in self.ctry_rid_med.index:
            rid = float(self.ctry_rid_med.loc[country_code])
        else:
            rid = self.global_rid_med

        return float(lon), float(lat), rid

    def predict_single(
        self,
        restaurant_name: str,
        country_code: int,
        city: str,
        locality: str,
        cuisines: str,
        average_cost: float,
        currency: str,
        price_range: int,
        votes: int,
        table_booking: str,
        online_delivery: str,
    ) -> float:
        lon, lat, rid = self.resolve_location_defaults(country_code, city, locality)
        address = f"{locality}, {city}" if locality and city else (city or "")

        row = pd.DataFrame([{
            "Restaurant ID": rid,
            "Restaurant Name": restaurant_name.strip() or "Unnamed Restaurant",
            "Country Code": int(country_code),
            "City": city.strip() or "Unknown",
            "Address": address,
            "Locality": locality.strip() or "Unknown",
            "Locality Verbose": f"{locality}, {city}",
            "Longitude": lon,
            "Latitude": lat,
            "Cuisines": cuisines.strip() or "Unknown",
            "Average Cost for two": float(average_cost),
            "Currency": currency,
            "Has Table booking": table_booking,
            "Has Online delivery": online_delivery,
            "Is delivering now": "No",
            "Switch to order menu": "No",
            "Price range": int(price_range),
            "Votes": int(votes),
        }])

        X_cb = self.transform_dataframe(row)
        pred = float(self.model.predict(X_cb)[0])
        return float(np.clip(pred, 1.0, 5.0))
