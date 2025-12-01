import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pathlib

from src.data_gen import generate_synthetic
from src.peaks import detect_peaks
from src.recommender import default_devices, recommend_load_shift
from src.models.baseline import naive_forecast, xgb_train_predict


# ---------------- Utils ----------------
def inject_local_css(path: str):
    css = pathlib.Path(path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------------- Page config & theme ----------------
st.set_page_config(page_title="SmartLoad24", layout="wide")
inject_local_css("pink.css")

st.title("⚡ ENERGOMIND — 24h predikcija i preporuke")
st.caption(
    "AI + HPC demo: XGBoost baseline, detekcija pikova, i jednostavne preporuke za pomjeranje opterećenja."
)


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Podešavanja")

    year = st.selectbox("Godina (sintetički podaci)", [2024, 2025], index=0, key="year")
    horizon = st.slider("Horizon (h)", 6, 48, 24, step=1, key="horizon")
    use_xgb = st.checkbox("Koristi XGBoost (u suprotnom naivni)", value=True, key="use_xgb")
    q_peak = st.slider("Prag pika (kvantil)", 80, 99, 90, step=1, key="q_peak")

    st.markdown("### 🏙️ Grad u Crnoj Gori")
    city_pop = {
        "Podgorica": 190000,
        "Nikšić": 72000,
        "Herceg Novi": 30000,
        "Pljevlja": 27000,
        "Bar": 46000,
        "Budva": 22000,
        "Tivat": 15000,
        "Kotor": 22000,
        "Cetinje": 15000,
        "Berane": 33000,
        "Bijelo Polje": 44000,
        "Ulcinj": 20000,
        "Danilovgrad": 19000,
        "Rožaje": 23000,
        "Kolašin": 8000,
        "Mojkovac": 9000,
        "Žabljak": 3500,
        "Andrijevica": 4500,
        "Plav": 9000,
        "Plužine": 3000,
        "Šavnik": 2000,
        "Drugi / ručni unos": None,
    }

    city = st.selectbox("Izaberi grad", list(city_pop.keys()), key="city_sel")
    avg_pph = st.number_input(
        "Prosjek osoba po domaćinstvu",
        min_value=2.0,
        max_value=4.5,
        value=3.2,
        step=0.1,
        key="avg_pph",
    )

    if city != "Drugi / ručni unos":
        households_auto = None if city_pop[city] is None else int(round(city_pop[city] / avg_pph))
        st.write(
            f"Procijenjen broj domaćinstava: **{households_auto:,}**"
            if households_auto
            else "—"
        )
        use_auto_households = st.checkbox(
            "Koristi automatsku procjenu", value=True, key="use_auto_households"
        )
    else:
        households_auto = None
        use_auto_households = False

    households_manual = st.number_input(
        "Broj domaćinstava (ručno)",
        min_value=1000,
        max_value=400000,
        value=250000,
        step=1000,
        key="hh_manual",
    )

    households = households_manual if not use_auto_households else (households_auto or households_manual)

    st.markdown("### 💡 Prikaz po domaćinstvu i cijene")
    per_house = st.checkbox("Prikaži po kući", value=True, key="per_house_cb")

    price_day = st.number_input(
        "Cijena DAN (€/kWh)",
        min_value=0.0,
        value=0.12,
        step=0.01,
        format="%.2f",
        key="price_day",
    )
    price_night = st.number_input(
        "Cijena NOĆ (€/kWh)",
        min_value=0.0,
        value=0.08,
        step=0.01,
        format="%.2f",
        key="price_night",
    )

    uploaded = st.file_uploader(
        "📁 Učitaj ENTSO-E CSV (Montenegro – Actual Total Load)", type=["csv"], key="csv_upload"
    )


# ---------------- Data loading ----------------
@st.cache_data(show_spinner=False)
def load_synth(year_: int, per_house_: bool, households_: int) -> pd.DataFrame:
    start = f"{year_}-01-01"
    end = f"{year_}-12-31 23:00"
    df_ = generate_synthetic(start, end, freq="H")

    # df_['consumption_kWh'] je već kWh/h (agregat). Ako tražiš po kući, podijeli broj domaćinstava.
    if per_house_:
        df_["consumption_kWh"] = df_["consumption_kWh"] / max(households_, 1)

    return df_


def load_entsoe_csv(file, per_house_: bool, households_: int) -> pd.DataFrame:
    df_ = pd.read_csv(file)

    time_col = "Time (CET/CEST)"
    actual_col = "Actual Total Load [MW] - Montenegro (ME)"
    forecast_col = "Day-ahead Total Load Forecast [MW] - Montenegro (ME)"

    df_["timestamp"] = pd.to_datetime(
        df_[time_col].str.split(" - ").str[0],
        format="%d.%m.%Y %H:%M",
        errors="coerce",
    )

    df_[actual_col] = pd.to_numeric(df_[actual_col], errors="coerce")
    df_[forecast_col] = pd.to_numeric(df_[forecast_col], errors="coerce")

    # MW -> kWh/h (energija po satu)
    df_["consumption_kWh"] = df_[actual_col] * 1000.0

    # Skaliranje: Ulcinj ~3.2% ukupne potrošnje Crne Gore
    df_["consumption_kWh"] *= (20000 / 620000)

    # Ako želiš per-house prikaz, OBAVEZNO podijeli kWh sa brojem domaćinstava
    if per_house_:
        df_["consumption_kWh"] = df_["consumption_kWh"] / max(households_, 1)

    # Helper kolone
    df_["hour"] = df_["timestamp"].dt.hour
    df_["dayofweek"] = df_["timestamp"].dt.dayofweek
    df_["is_weekend"] = (df_["dayofweek"] >= 5).astype(int)
    df_["tariff_zone"] = np.where(
        (df_["hour"] >= 23) | (df_["hour"] < 7),
        "jeftina",
        "skupa",
    )
    df_["temperature"] = 15 + 10 * np.sin(2 * np.pi * df_["timestamp"].dt.dayofyear / 365.0)

    df_ = df_.dropna(subset=["timestamp", "consumption_kWh"])
    return df_


# Odabir izvora
if uploaded is not None:
    df = load_entsoe_csv(uploaded, per_house, households)
    st.sidebar.success("✅ Uspješno učitani ENTSO-E podaci za CG")
else:
    df = load_synth(year, per_house, households)
    st.sidebar.info("ℹ️ Koriste se sintetički podaci (nije učitan CSV)")


# ---------------- Historical ----------------
st.subheader("Istorijski podaci (poslednjih 7 dana)")
hist_tail = df.tail(24 * 7).set_index("timestamp")[["consumption_kWh"]]
st.line_chart(hist_tail)

st.divider()


# ---------------- Forecast ----------------
st.subheader("Predikcija sledećih 24–48h")

refresh = st.button("🔁 Ažuriraj prognozu sada", key="refresh_btn")

if use_xgb or refresh:
    with st.spinner("Treniram XGBoost i računam predikciju..."):
        pred_df, mae = xgb_train_predict(df, horizon_h=horizon, lags=24)

    unit_hint = "kWh/kuća" if per_house else "kWh (agregat)"
    st.info(f"XGBoost MAE (validacija): {mae:.3f} {unit_hint}")

    if refresh:
        st.success("✅ Prognoza je uspješno ažurirana!")
else:
    pred_df = naive_forecast(df, horizon_h=horizon)
    st.info("Naivni model: koristi vrijednosti od istog sata prethodnog dana.")

# --- SANITY CHECK (po kući / agregat) ---
avg_mix_price = 0.10  # gruba prosječna cijena (miks dan/noć)
daily_kwh_per_house = float(pred_df["pred_kWh"].sum())  # suma 24h
est_cost_per_house = daily_kwh_per_house * avg_mix_price

mode_txt = "po KUĆI" if per_house else "ZA GRAD (agregat)"
st.caption(
    f"Sanity check — {mode_txt}, horizont 24h: "
    f"{daily_kwh_per_house:.1f} kWh ≈ {est_cost_per_house:.2f} €"
)

# Enrich forecast
pred_df = pred_df.copy()
pred_df["hour"] = pred_df["timestamp"].dt.hour
pred_df["tariff_zone"] = np.where(
    (pred_df["hour"] >= 23) | (pred_df["hour"] < 7),
    "jeftina",
    "skupa",
)

# Peaks
mask, thr = detect_peaks(pred_df["pred_kWh"], q=q_peak / 100.0)
pred_df["is_peak"] = mask

# Graph with red peak markers
fig = px.line(pred_df, x="timestamp", y="pred_kWh", title="Predviđena potrošnja (24–48h)")
fig.add_scatter(
    x=pred_df.loc[pred_df["is_peak"], "timestamp"],
    y=pred_df.loc[pred_df["is_peak"], "pred_kWh"],
    mode="markers",
    name="Pikovi",
    marker=dict(color="red", size=8),
)
st.plotly_chart(fig, use_container_width=True)

c1, c2, c3 = st.columns(3)
c1.metric("Maks. predikcija (kWh/h)", f"{pred_df['pred_kWh'].max():.2f}")
c2.metric("Prosjek (kWh/h)", f"{pred_df['pred_kWh'].mean():.2f}")
c3.metric("Prag pika (kWh/h)", f"{thr:.2f}")

st.divider()


# ---------------- Recommendations ----------------
st.subheader("Preporuke (greedy load shifting)")

devices = default_devices()
fc_for_rec = pred_df[["timestamp", "pred_kWh", "hour", "tariff_zone"]]

schedule_df, recs_df = recommend_load_shift(fc_for_rec, devices)

if recs_df.empty:
    st.write("Nema fleksibilnih uređaja ili preporuka za izabrani horizont.")
else:
    st.dataframe(recs_df, use_container_width=True)

# Effect visualization + cost/savings
if not schedule_df.empty:
    merged = pred_df.merge(
        schedule_df.groupby("timestamp")["power_kw"].sum().rename("sched_kw"),
        on="timestamp",
        how="left",
    )
    merged["sched_kw"] = merged["sched_kw"].fillna(0.0)

    # ilustrativno “poravnanje” (dio vrha se pomjera)
    merged["adjusted_pred_kWh"] = np.maximum(merged["pred_kWh"] - merged["sched_kw"] * 0.5, 0.0)

    # --- REALNIJE POMJERANJE OPTEREĆENJA (skini s pikaa, dodaj u ciljne sate) ---
    adj = merged["pred_kWh"].to_numpy().astype(float)  # kopija predikcije
    ts = merged["timestamp"].to_list()

    # 1) Definiši pik-sate: koristi kvantilni prag koji već imaš (thr)
    peak_mask = merged["pred_kWh"].values >= thr
    peak_idx_sorted = np.argsort(merged["pred_kWh"].values)[::-1]  # od najvećih ka manjim
    peak_idx_sorted = [i for i in peak_idx_sorted if peak_mask[i]]

    # 2) Sastavi listu "ciljnih sati" iz schedule_df (koliko kWh treba DODATI u svaki sat)
    # Pretpostavka: power_kw ~ kWh za 1h trajanja
    target_add = {}  # {timestamp -> kWh_to_add}

    if not schedule_df.empty:
        for _, row in schedule_df.iterrows():
            t = row["timestamp"]
            e = float(row.get("power_kw", 0.0))  # kWh jer je 1h slot
            target_add[t] = target_add.get(t, 0.0) + e

    # 3) Za svaku ciljnu tačku: skini energiju s pikaa i dodaj na cilj
    for t_target, e_need in target_add.items():
        if e_need <= 0:
            continue

        # nađi indeks ciljnog časa
        if t_target in ts:
            idx_target = ts.index(t_target)
        else:
            continue

        # dok treba dodati e_need kWh, oduzimaj sa najviših pikaa
        j = 0
        while e_need > 1e-9 and j < len(peak_idx_sorted):
            i_peak = peak_idx_sorted[j]

            if i_peak == idx_target:
                j += 1
                continue

            # koliko smijemo skinuti sa pik-sata? (ne dozvoli negativno)
            can_take = min(adj[i_peak], e_need)

            if can_take > 0:
                adj[i_peak] -= can_take
                adj[idx_target] += can_take
                e_need -= can_take

            # idi na sledeći pik-sat
            if adj[i_peak] <= 1e-9:
                j += 1
            else:
                # i dalje ima na i_peak, ali probaj i sledeći da ravnomjernije rasporediš
                j += 1

    # rezultat
    merged["adjusted_pred_kWh"] = adj

    st.subheader("Učinak preporuka (vizuelizacija)")
    fig2 = px.line(
        merged,
        x="timestamp",
        y=["pred_kWh", "adjusted_pred_kWh"],
        labels={"value": "kWh/h", "variable": "serija"},
    )
    st.plotly_chart(fig2, use_container_width=True)

    # --------- Trošak i ušteda (po kući i za grad) ----------
    st.subheader("💶 Trošak i ušteda")

    def hour_price(h):
        return price_night if (h >= 23 or h < 7) else price_day

    if "hour" not in merged.columns:
        merged["hour"] = merged["timestamp"].dt.hour

    merged["price"] = merged["hour"].apply(hour_price)

    # 1) Računaj uvijek prvo "po kući" (ako je per_house=False, ovo je agregat)
    cost_before_house = float((merged["pred_kWh"] * merged["price"]).sum())
    cost_after_house = float((merged["adjusted_pred_kWh"] * merged["price"]).sum())

    saving_abs_house = cost_before_house - cost_after_house
    saving_pct_house = (
        (saving_abs_house / cost_before_house * 100.0) if cost_before_house > 0 else 0.0
    )

    # 2) Skaliraj na grad samo ako je per_house=True (inače je već agregat)
    N = households or 0

    if per_house:
        cost_before_city = cost_before_house * N
        cost_after_city = cost_after_house * N
        saving_abs_city = saving_abs_house * N
        saving_pct_city = saving_pct_house
    else:
        cost_before_city = cost_before_house
        cost_after_city = cost_after_house
        saving_abs_city = saving_abs_house
        saving_pct_city = saving_pct_house

    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown("**Po kući (24h)**" if per_house else "**Agregatni prikaz (24h)**")
        st.metric("Trošak bez preporuka", f"{cost_before_house:.2f} €")
        st.metric("Trošak sa preporukama", f"{cost_after_house:.2f} €")
        st.metric("Ušteda", f"{saving_abs_house:.2f} €", f"{saving_pct_house:.2f}%")

    with c_right:
        if per_house:
            st.markdown(f"**Za grad (24h)** \n({N:,} domaćinstava)")
        else:
            st.markdown("**Za grad (24h)**")

        st.metric("Trošak bez preporuka", f"{cost_before_city:,.2f} €")
        st.metric("Trošak sa preporukama", f"{cost_after_city:,.2f} €")
        st.metric("Ušteda", f"{saving_abs_city:,.2f} €", f"{saving_pct_city:.2f}%")





