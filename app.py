import streamlit as st
import pandas as pd
import plotly.express as px
from predictor import (
    RestaurantRatingPipeline,
    COUNTRY_NAMES,
    CURRENCY_DISPLAY,
    CITY_DISPLAY_MAP,
    MODEL_BENCHMARKS,
)

st.set_page_config(
    page_title="Restaurant Rating Predictor",
    page_icon="🍽️",
    layout="wide",
)

# COUNTRY ISO CODES FOR CRISP FLAG IMAGES
COUNTRY_ISO = {
    1: "in",     # India
    14: "au",    # Australia
    30: "br",    # Brazil
    37: "ca",    # Canada
    94: "id",    # Indonesia
    148: "nz",   # New Zealand
    162: "ph",   # Philippines
    166: "qa",   # Qatar
    184: "sg",   # Singapore
    189: "za",   # South Africa
    191: "lk",   # Sri Lanka
    208: "tr",   # Turkey
    214: "ae",   # UAE
    215: "gb",   # UK
    216: "us",   # USA
}


# CURATED FOOD IMAGES BY CUISINE KEYWORD
FOOD_BANNER_CARDS = [
    {"title": "Indian & Mughlai", "img": "https://images.unsplash.com/photo-1585937421612-70a008356fbe?w=600&q=80"},
    {"title": "Japanese & Sushi", "img": "https://images.unsplash.com/photo-1579871494447-9811cf80d66c?w=600&q=80"},
    {"title": "Italian & Pizza", "img": "https://images.unsplash.com/photo-1513104890138-7c749659a591?w=600&q=80"},
    {"title": "Continental & Grill", "img": "https://images.unsplash.com/photo-1544025162-d76694265947?w=600&q=80"},
    {"title": "Artisan Desserts", "img": "https://images.unsplash.com/photo-1551024601-bec78aea704b?w=600&q=80"},
]

CUISINE_IMAGES = {
    "north indian": "https://images.unsplash.com/photo-1585937421612-70a008356fbe?w=600&q=80",
    "south indian": "https://images.unsplash.com/photo-1630383249896-424e482df921?w=600&q=80",
    "indian": "https://images.unsplash.com/photo-1585937421612-70a008356fbe?w=600&q=80",
    "mughlai": "https://images.unsplash.com/photo-1563379091339-03b21ab4a4f8?w=600&q=80",
    "biryani": "https://images.unsplash.com/photo-1563379091339-03b21ab4a4f8?w=600&q=80",
    "chinese": "https://images.unsplash.com/photo-1563245372-f21724e3856d?w=600&q=80",
    "asian": "https://images.unsplash.com/photo-1563245372-f21724e3856d?w=600&q=80",
    "japanese": "https://images.unsplash.com/photo-1579871494447-9811cf80d66c?w=600&q=80",
    "sushi": "https://images.unsplash.com/photo-1579871494447-9811cf80d66c?w=600&q=80",
    "italian": "https://images.unsplash.com/photo-1513104890138-7c749659a591?w=600&q=80",
    "pizza": "https://images.unsplash.com/photo-1513104890138-7c749659a591?w=600&q=80",
    "burger": "https://images.unsplash.com/photo-1568901346375-23c9450c58cd?w=600&q=80",
    "american": "https://images.unsplash.com/photo-1568901346375-23c9450c58cd?w=600&q=80",
    "fast food": "https://images.unsplash.com/photo-1561758033-d89a9ad46330?w=600&q=80",
    "cafe": "https://images.unsplash.com/photo-1509042239860-f550ce710b93?w=600&q=80",
    "coffee": "https://images.unsplash.com/photo-1509042239860-f550ce710b93?w=600&q=80",
    "bubble tea": "https://images.unsplash.com/photo-1558857563-b371033873b8?w=600&q=80",
    "bakery": "https://images.unsplash.com/photo-1551024601-bec78aea704b?w=600&q=80",
    "desserts": "https://images.unsplash.com/photo-1551024601-bec78aea704b?w=600&q=80",
    "ice cream": "https://images.unsplash.com/photo-1497034825429-c343d7c6a68f?w=600&q=80",
    "seafood": "https://images.unsplash.com/photo-1615141982883-c7ad0e69fd62?w=600&q=80",
    "mexican": "https://images.unsplash.com/photo-1565299585323-38d6b0865b47?w=600&q=80",
    "thai": "https://images.unsplash.com/photo-1559314809-0d155014e29e?w=600&q=80",
    "continental": "https://images.unsplash.com/photo-1544025162-d76694265947?w=600&q=80",
    "default": "https://images.unsplash.com/photo-1504674900247-0877df9cc836?w=600&q=80",
}


def get_single_cuisine_image(cuisine_name: str) -> str:
    low = cuisine_name.lower().strip()
    for key, url in CUISINE_IMAGES.items():
        if key in low:
            return url
    return CUISINE_IMAGES["default"]


def get_flag_url(country_code: int | None) -> str:
    if country_code is None:
        return "https://flagcdn.com/w80/un.png"
    iso = COUNTRY_ISO.get(country_code, "un")
    return f"https://flagcdn.com/w80/{iso}.png"


# CUSTOM CSS STYLING
st.markdown(
    """
    <style>
    .hero-box {
        background-image: linear-gradient(rgba(15, 17, 26, 0.72), rgba(15, 17, 26, 0.82)),
                          url("https://images.unsplash.com/photo-1517248135467-4c7edcad34c4?w=1400&q=80");
        background-size: cover;
        background-position: center;
        padding: 34px 30px;
        border-radius: 18px;
        color: white;
        margin-bottom: 20px;
        border: 1px solid rgba(255,255,255,0.12);
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
    }
    .hero-title {
        font-size: 36px;
        font-weight: 800;
        margin: 0 0 8px 0;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        font-size: 15px;
        color: #e2e8f0;
        margin: 0;
        max-width: 780px;
    }
    .food-card {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 4px 14px rgba(0,0,0,0.18);
        background: #1e212b;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .food-card img {
        width: 100%;
        height: 110px;
        object-fit: cover;
        display: block;
    }
    .food-card-title {
        padding: 8px 6px;
        font-size: 13px;
        font-weight: 600;
        color: #f8fafc;
    }
    .selected-food-card {
        border-radius: 12px;
        overflow: hidden;
        background: #1e212b;
        border: 1px solid rgba(255, 140, 0, 0.45);
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.22);
        margin-top: 6px;
        margin-bottom: 12px;
    }
    .selected-food-card img {
        width: 100%;
        height: 95px;
        object-fit: cover;
        display: block;
    }
    .selected-food-lbl {
        padding: 6px 4px;
        font-size: 12px;
        font-weight: 600;
        color: #fbbf24;
    }
    .kpi-card {
        background: #1e212b;
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 14px;
        padding: 15px 16px;
        text-align: center;
    }
    .kpi-val {
        font-size: 25px;
        font-weight: 800;
        color: #ff8c00;
        margin: 0;
    }
    .kpi-lbl {
        font-size: 12px;
        color: #cbd5e1;
        margin: 4px 0 0 0;
        font-weight: 600;
    }
    .flag-strip {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 14px;
        background: #1e212b;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.1);
        margin-bottom: 14px;
    }
    .minimal-footer {
        margin-top: 44px;
        padding-top: 14px;
        border-top: 1px solid rgba(255,255,255,0.08);
        text-align: center;
        font-size: 11px;
        color: #8892a0;
        letter-spacing: 0.4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_pipeline():
    return RestaurantRatingPipeline()


pipeline = load_pipeline()
df = pipeline.rating_df


def format_city(city_raw: str) -> str:
    return CITY_DISPLAY_MAP.get(city_raw, city_raw)


def format_currency(curr_raw: str) -> str:
    return CURRENCY_DISPLAY.get(curr_raw, curr_raw)


def get_rating_badge(rating: float):
    if rating >= 4.5:
        return "Excellent", "#16a34a"
    elif rating >= 4.0:
        return "Very Good", "#22c55e"
    elif rating >= 3.5:
        return "Good", "#eab308"
    elif rating >= 2.5:
        return "Average", "#f97316"
    return "Poor", "#ef4444"


# HERO BANNER & FOOD SHOWCASE
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🍽️ Global Restaurant Rating Predictor</div>
        <p class="hero-sub">
            Discover and forecast restaurant ratings across 15 countries using our CatBoost Regressor
            (<b>R² = 0.7481</b>, <b>MAE = 0.2107</b>) engineered with spatial Haversine KNN,
            smoothed target encodings, and NLP cuisine embeddings.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

food_cols = st.columns(len(FOOD_BANNER_CARDS))
for col, item in zip(food_cols, FOOD_BANNER_CARDS):
    col.markdown(
        f"""
        <div class="food-card">
            <img src="{item['img']}" alt="{item['title']}">
            <div class="food-card-title">{item['title']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# Top KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.markdown(f'<div class="kpi-card"><p class="kpi-val">{len(df):,}</p><p class="kpi-lbl">Rated Restaurants</p></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="kpi-card"><p class="kpi-val">{len(COUNTRY_NAMES)}</p><p class="kpi-lbl">Countries Covered</p></div>', unsafe_allow_html=True)
k3.markdown('<div class="kpi-card"><p class="kpi-val">135</p><p class="kpi-lbl">Engineered Features</p></div>', unsafe_allow_html=True)
k4.markdown('<div class="kpi-card"><p class="kpi-val">0.7481</p><p class="kpi-lbl">CatBoost R² Score</p></div>', unsafe_allow_html=True)

st.write("")

# MAIN TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Predict Restaurant Rating",
    "🌍 Global Country Explorer",
    "📂 Batch CSV Prediction",
    "📊 Model Benchmarks & Insights",
])


# SINGLE PREDICTION

with tab1:
    left_col, right_col = st.columns([2, 1.15], gap="large")

    with left_col:
        st.subheader("1. Country, City & Identity")
        r_name = st.text_input(
            "Restaurant Name",
            value="",
            placeholder="Enter restaurant name",
        )

        c1, c2, c3 = st.columns(3)
        country_codes = sorted(pipeline.cities_by_country.keys())
        country_code = c1.selectbox(
            "Country",
            options=country_codes,
            index=None,
            placeholder="Select country",
            format_func=lambda cc: f"{COUNTRY_NAMES.get(cc, f'Code {cc}')}",
        )

        cities = pipeline.cities_by_country.get(country_code, []) if country_code is not None else []
        city = c2.selectbox(
            "City",
            options=cities,
            index=None,
            placeholder="Select city",
            format_func=format_city,
        )

        localities = (
            pipeline.localities_by_city.get((country_code, city), [city])
            if (country_code is not None and city is not None)
            else []
        )
        locality = c3.selectbox(
            "Locality",
            options=localities,
            index=None,
            placeholder="Select locality",
        )

        # Live Flag Banner once country is selected
        flag_url = get_flag_url(country_code)
        if country_code is not None:
            country_label = COUNTRY_NAMES.get(country_code, f"Country {country_code}")
            city_text = format_city(city) if city else "Select a city"
            loc_text = locality if locality else "Select a locality"
            st.markdown(
                f"""
                <div class="flag-strip">
                    <img src="{flag_url}" width="44" style="border-radius: 5px; border: 1px solid rgba(255,255,255,0.2);">
                    <div>
                        <div style="font-weight: 700; font-size: 15px; color: #f8fafc;">{country_label} &bull; {city_text}</div>
                        <div style="font-size: 12px; color: #94a3b8;">Locality: {loc_text}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("2. Cuisines & Menu Pricing")
        selected_cuisines = st.multiselect(
            "Select Food / Cuisines",
            options=pipeline.all_cuisines,
            default=[],
            placeholder="Select food / cuisines",
        )

        # Display food image cards right below the food/cuisine selector
        if selected_cuisines:
            shown_cuisines = selected_cuisines[:4]
            f_cols = st.columns(max(len(shown_cuisines), 4))
            for idx, cname in enumerate(shown_cuisines):
                c_img = get_single_cuisine_image(cname)
                badge_tag = "Primary" if idx == 0 else f"#{idx + 1}"
                f_cols[idx].markdown(
                    f"""
                    <div class="selected-food-card">
                        <img src="{c_img}" alt="{cname}">
                        <div class="selected-food-lbl">{cname} ({badge_tag})</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        c4, c5, c6 = st.columns(3)
        default_curr = pipeline.country_currency.get(country_code) if country_code is not None else None
        curr_idx = pipeline.all_currencies.index(default_curr) if default_curr in pipeline.all_currencies else None
        currency = c4.selectbox(
            "Currency",
            options=pipeline.all_currencies,
            index=curr_idx,
            placeholder="Select currency",
            format_func=format_currency,
        )

        average_cost = c5.number_input(
            "Average Cost for Two",
            min_value=0.0,
            max_value=1000000.0,
            value=None,
            step=50.0,
            placeholder="Enter cost for two",
        )
        price_range = c6.selectbox(
            "Price Tier",
            options=[1, 2, 3, 4],
            index=None,
            placeholder="Select price tier",
            format_func=lambda p: f"Tier {p} ({'$' * p})",
        )

        st.subheader("3. Customer Votes & Dining Services")
        c7, c8, c9 = st.columns(3)
        votes = c7.number_input(
            "Total Votes",
            min_value=1,
            max_value=50000,
            value=None,
            step=10,
            placeholder="Enter total votes",
        )
        table_booking = c8.radio("Table Booking", ["Yes", "No"], index=None, horizontal=True)
        online_delivery = c9.radio("Online Delivery", ["Yes", "No"], index=None, horizontal=True)

    with right_col:
        st.subheader("Live Preview & Prediction")
        primary_food_img = get_single_cuisine_image(selected_cuisines[0] if selected_cuisines else "default")
        preview_name = r_name.strip() if r_name.strip() else "Enter restaurant name..."
        preview_cuisines = ", ".join(selected_cuisines) if selected_cuisines else "No cuisine selected yet"

        st.markdown(
            f"""
            <div style="border-radius: 14px; overflow: hidden; border: 1px solid rgba(255,255,255,0.12); margin-bottom: 14px; box-shadow: 0 4px 14px rgba(0,0,0,0.2);">
                <img src="{primary_food_img}" style="width: 100%; height: 175px; object-fit: cover; display: block;">
                <div style="padding: 12px 14px; background: #ffffff; display: flex; align-items: center; justify-content: space-between;">
                    <div>
                        <div style="font-weight: 700; font-size: 16px; color: #111;">{preview_name}</div>
                        <div style="font-size: 12px; color: #555;">{preview_cuisines}</div>
                    </div>
                    <img src="{flag_url}" width="34" style="border-radius: 4px; border: 1px solid #ddd;">
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🚀 Predict Aggregate Rating", type="primary", use_container_width=True):
            missing_fields = []
            if not r_name.strip():
                missing_fields.append("Restaurant Name")
            if country_code is None:
                missing_fields.append("Country")
            if city is None:
                missing_fields.append("City")
            if locality is None:
                missing_fields.append("Locality")
            if not selected_cuisines:
                missing_fields.append("Food / Cuisines")
            if currency is None:
                missing_fields.append("Currency")
            if average_cost is None:
                missing_fields.append("Average Cost for Two")
            if price_range is None:
                missing_fields.append("Price Tier")
            if votes is None:
                missing_fields.append("Total Votes")
            if table_booking is None:
                missing_fields.append("Table Booking")
            if online_delivery is None:
                missing_fields.append("Online Delivery")

            if missing_fields:
                st.warning(f"Please fill in: {', '.join(missing_fields)}")
            else:
                lon, lat, _ = pipeline.resolve_location_defaults(country_code, city, locality)
                cuisines_str = ", ".join(selected_cuisines)
                pred = pipeline.predict_single(
                    restaurant_name=r_name,
                    country_code=country_code,
                    city=city,
                    locality=locality,
                    cuisines=cuisines_str,
                    average_cost=average_cost,
                    currency=currency,
                    price_range=price_range,
                    votes=votes,
                    table_booking=table_booking,
                    online_delivery=online_delivery,
                )

                tier_label, badge_color = get_rating_badge(pred)
                stars = "★" * int(round(pred)) + "☆" * (5 - int(round(pred)))

                st.markdown(
                    f"""
                    <div style="padding: 22px; border-radius: 16px; border: 2px solid {badge_color}; text-align: center; background: #1e212b; box-shadow: 0 8px 24px rgba(0,0,0,0.25);">
                        <div style="font-size: 12px; color: #cbd5e1; font-weight: 600;">PREDICTED AGGREGATE RATING</div>
                        <div style="font-size: 52px; font-weight: 900; color: {badge_color}; line-height: 1.1; margin: 6px 0;">
                            {pred:.2f} <span style="font-size: 22px; color: #94a3b8;">/ 5.0</span>
                        </div>
                        <div style="font-size: 20px; color: #f59e0b; letter-spacing: 2px; margin-bottom: 10px;">{stars}</div>
                        <span style="background-color: {badge_color}; color: white; padding: 5px 16px; border-radius: 20px; font-weight: 700; font-size: 13px;">
                            {tier_label}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.write("")
                st.progress(pred / 5.0)

                if lon != 0.0 and lat != 0.0:
                    st.caption(f"📍 Locality Coordinates: {lat:.4f}, {lon:.4f}")
                    st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=12)

# TAB 2: GLOBAL COUNTRY FLAGS & STATS GALLERY

with tab2:
    st.subheader("🌍 Countries & Culinary Markets in the Dataset")
    st.markdown("Explore average ratings and restaurant counts across all **15 countries** represented in the model.")

    country_summary = (
        df.groupby("Country Code")
        .agg(
            Restaurants=("Restaurant ID", "count"),
            Avg_Rating=("Aggregate rating", "mean"),
            Avg_Votes=("Votes", "mean"),
        )
        .reset_index()
        .sort_values("Restaurants", ascending=False)
    )

    cols = st.columns(5)
    for idx, row_data in enumerate(country_summary.itertuples()):
        cc = int(row_data._1)
        cname = COUNTRY_NAMES.get(cc, f"Code {cc}")
        f_url = get_flag_url(cc)
        col = cols[idx % 5]
        col.markdown(
            f"""
            <div style="background: #1e212b; border: 1px solid rgba(255,255,255,0.1); border-radius: 14px; padding: 14px; text-align: center; margin-bottom: 14px;">
                <img src="{f_url}" width="54" style="border-radius: 6px; border: 1px solid rgba(255,255,255,0.2); margin-bottom: 8px;">
                <div style="font-weight: 700; font-size: 15px; color: #f8fafc;">{cname}</div>
                <div style="font-size: 13px; color: #ff8c00; font-weight: 700; margin-top: 4px;">⭐ {row_data.Avg_Rating:.2f} Avg</div>
                <div style="font-size: 12px; color: #94a3b8;">{row_data.Restaurants:,} Restaurants</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# BATCH CSV PREDICTION
with tab3:
    st.subheader("📂 Bulk CSV Rating Prediction")
    st.markdown(
        "Upload a CSV file containing the standard Zomato dataset columns to generate predictions for multiple restaurants at once."
    )

    sample_csv = (
        df.head(5)
        .drop(columns=["Aggregate rating", "Rating color", "Rating text"], errors="ignore")
        .to_csv(index=False)
    )
    st.download_button(
        "⬇️ Download Sample CSV Template",
        data=sample_csv,
        file_name="sample_restaurants.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Restaurant CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        batch_df.columns = batch_df.columns.str.strip()

        if st.button("Run Batch Prediction", type="primary"):
            with st.spinner("Generating 135 engineered features and running CatBoost..."):
                X_batch = pipeline.transform_dataframe(batch_df)
                preds = pipeline.model.predict(X_batch).clip(1.0, 5.0)
                result_df = batch_df.copy()
                result_df["Predicted Rating"] = preds.round(2)
                result_df["Predicted Tier"] = [get_rating_badge(r)[0] for r in preds]

            st.success(f"Completed predictions for {len(result_df)} restaurants!")
            st.dataframe(result_df, use_container_width=True)

            st.download_button(
                "⬇️ Download Predictions CSV",
                data=result_df.to_csv(index=False),
                file_name="predicted_restaurant_ratings.csv",
                mime="text/csv",
            )

# ---------------------------------------------------------
# TAB 4: MODEL & DATA ANALYTICS
# ---------------------------------------------------------
with tab4:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Regression Model Benchmarks")
        bench_df = pd.DataFrame(MODEL_BENCHMARKS)
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        fig_r2 = px.bar(
            bench_df,
            x="Model",
            y="R2",
            text="R2",
            color="Model",
            title="R² Score Comparison Across Trained Models",
        )
        fig_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_r2.update_layout(yaxis_range=[0, 0.85], showlegend=False)
        st.plotly_chart(fig_r2, use_container_width=True)

    with col_b:
        st.subheader("Top 15 Feature Importances (CatBoost)")
        imp_df = (
            pd.DataFrame({
                "Feature": pipeline.feature_names,
                "Importance": pipeline.model.get_feature_importance(),
            })
            .sort_values("Importance", ascending=False)
            .head(15)
        )

        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 15 Most Influential Features",
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_imp, use_container_width=True)

    st.subheader("Rated Restaurants Distribution")
    fig_dist = px.histogram(
        df,
        x="Aggregate rating",
        nbins=25,
        color="Rating text",
        title="Distribution of Rated Restaurants by Rating Tier",
    )
    st.plotly_chart(fig_dist, use_container_width=True)

# ---------------------------------------------------------
# MINIMAL FOOTER
# ---------------------------------------------------------
st.markdown(
    '<div class="minimal-footer">Develop by ARNAB MAJEE</div>',
    unsafe_allow_html=True,
)