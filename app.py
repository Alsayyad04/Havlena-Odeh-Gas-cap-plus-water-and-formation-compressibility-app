import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import linregress
from io import BytesIO

# ------------------------------------------------------------------
# 1. PAGE CONFIGURATION & STYLING
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Reservoir Insights | Gas-Cap MBE",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS to make metrics pop and tidy up the UI
st.markdown("""
<style>
    .big-font { font-size:18px !important; }
    div[data-testid="metric-container"] {
        background-color: #f0f2f6;
        border: 1px solid #e0e0e0;
        padding: 10px;
        border-radius: 10px;
        text-align: center;
    }
    .main-header { font-family: 'Helvetica Neue', sans-serif; color: #0E1117; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 2. CORE LOGIC (WITH OPTIONAL COMPRESSIBILITY)
# ------------------------------------------------------------------
def unit_scale_np(unit: str) -> float:
    """Convert Np to STB."""
    u = unit.upper()
    if u == "STB":
        return 1.0
    if u == "MSTB":
        return 1.0e3
    if u == "MMSTB":
        return 1.0e6
    raise ValueError(f"Unsupported Np unit: {unit}")


def unit_scale_gp(unit: str) -> float:
    """Convert Gp to SCF."""
    u = unit.upper()
    if u == "SCF":
        return 1.0
    if u == "MMSCF":
        return 1.0e6
    if u == "BSCF":
        return 1.0e9
    raise ValueError(f"Unsupported Gp unit: {unit}")


def prepare_initial_params(prod_df: pd.DataFrame, init_df: pd.DataFrame):
    """Read initial values (pi, Boi, Bgi, Rsi, Swc, Cf, Cw) with sensible defaults."""
    params = {}
    if {"Property", "Value"}.issubset(init_df.columns):
        for _, row in init_df.iterrows():
            key = str(row["Property"]).strip().lower()
            params[key] = row["Value"]

    init_row = prod_df["Np_STB"].idxmin()
    Boi_default = prod_df.loc[init_row, "Bo"]
    Rsi_default = prod_df.loc[init_row, "Rs"]
    Bgi_default = prod_df.loc[init_row, "Bg_rb_per_scf"]
    pi_default = prod_df.loc[init_row, "P"]

    return {
        "pi": params.get("pi", params.get("pi (psia)", pi_default)),
        "Boi": params.get("boi", Boi_default),
        "Bgi": params.get("bgi", Bgi_default),
        "Rsi": params.get("rsi", Rsi_default),
        "Swc": params.get("swc", 0.0),
        "Cw": params.get("cw", 0.0),
        "Cf": params.get("cf", 0.0),
        "init_row": init_row,
    }


def havlena_odeh_analysis(
    df_raw: pd.DataFrame,
    init_df: pd.DataFrame,
    np_unit: str,
    gp_unit: str,
    bg_unit: str,
):
    """
    Havlena–Odeh gas-cap analysis.

    - If Cf, Cw, Swc are zero → classic HO gas-cap (no compressibility term).
    - If Cf, Cw, Swc > 0 → includes pore-volume expansion term Efw.
    """

    # 1) Unit conversion
    np_scale = unit_scale_np(np_unit)
    gp_scale = unit_scale_gp(gp_unit)
    df = df_raw.copy()
    df["Np_STB"] = df["Np"] * np_scale
    df["Gp_SCF"] = df["Gp"] * gp_scale

    # 2) Bg conversion
    if bg_unit.startswith("rb/SCF"):
        df["Bg_rb_per_scf"] = df["Bg"]
    else:
        df["Bg_rb_per_scf"] = df["Bg"] / 5.615

    # 3) Initial parameters
    init = prepare_initial_params(df, init_df)
    Boi = init["Boi"]
    Bgi = init["Bgi"]
    Rsi = init["Rsi"]
    Swc = init["Swc"]
    Cf = init["Cf"]
    Cw = init["Cw"]
    pi = init["pi"]

    # 4) Standard calculations (no compressibility)
    df["Rp"] = 0.0
    mask_prod = df["Np_STB"] > 0
    df.loc[mask_prod, "Rp"] = df.loc[mask_prod, "Gp_SCF"] / df.loc[mask_prod, "Np_STB"]

    df["F"] = df["Np_STB"] * (
        df["Bo"] + (df["Rp"] - df["Rs"]) * df["Bg_rb_per_scf"]
    )
    df["Eo"] = (df["Bo"] - Boi) + (Rsi - df["Rs"]) * df["Bg_rb_per_scf"]
    df["Eg"] = Boi * (df["Bg_rb_per_scf"] / Bgi - 1.0)

    # 5) NEW: formation + water compressibility term (optional)
    # Efw = Boi * (Cf + Cw * Swc / (1 - Swc)) * (pi - P)
    if (Cf == 0 and Cw == 0) or (1.0 - Swc) <= 0:
        df["Efw"] = 0.0
    else:
        Cfw = Cf + Cw * Swc / (1.0 - Swc)
        df["Efw"] = Boi * Cfw * (pi - df["P"])

    # Effective oil expansion term including compressibility
    df["Eo_eff"] = df["Eo"] + df["Efw"]

    # Use Eo_eff in the Havlena–Odeh straight line
    df2 = df[(df["Np_STB"] > 0) & (df["Eo_eff"] > 0)].copy()
    x = df2["Eg"] / df2["Eo_eff"]
    y = df2["F"] / df2["Eo_eff"]

    slope, intercept, r_value, p_value, std_err = linregress(x, y)

    N_stb = intercept
    Nm = slope
    m = Nm / N_stb if N_stb != 0 else 0.0
    G_scf = m * N_stb * Boi / Bgi

    return {
        "N_stb": N_stb,
        "N_MMSTB": N_stb / 1.0e6,
        "m": m,
        "G_scf": G_scf,
        "G_BSCF": G_scf / 1.0e9,
        "r2": r_value ** 2,
        "init": init,
        "df_full": df,
        "df_reg": df2,
        "slope": slope,
        "intercept": intercept,
    }

# ------------------------------------------------------------------
# 2.5 USER GUIDE – ALWAYS SHOWN
# ------------------------------------------------------------------
def render_user_guide():
    """Display the step-by-step instructions for any user."""
    st.markdown(
        """
    ## 📘 User Guide – How to Use This App (Step by Step)

    This guide makes it easy for anyone to use the Havlena–Odeh gas-cap dashboard correctly.

    ---
    ### 1️⃣ Prepare your Excel file

    Your Excel file must contain **two sheets**:

    #### A. Production sheet (default name: `Production`)

    The first row must contain **exactly** these column names:

    - `P`  → average reservoir pressure (psia)  
    - `Np` → cumulative oil produced  
    - `Gp` → cumulative gas produced  
    - `Bo` → oil FVF (rb/STB)  
    - `Bg` → gas FVF (rb/SCF or ft³/SCF)  
    - `Rs` → solution GOR (SCF/STB)  

    🔹 The first row typically represents the **initial condition**  
    (Np = 0, Gp = 0, pi = initial pressure).

    #### B. Initial sheet (default name: `Initial`)

    This sheet must have two columns:

    - `Property`  
    - `Value`  

    Common entries include:

    - `pi`  → initial reservoir pressure (psia)  
    - `Boi` → initial oil formation volume factor (rb/STB)  
    - `Bgi` → initial gas formation volume factor (rb/SCF)  
    - `Rsi` → initial solution GOR (SCF/STB)  
    - `Swc` → connate water saturation (if not considered, use 0)  
    - `Cf`  → rock compressibility (psi⁻¹, use 0 if neglected)  
    - `Cw`  → water compressibility (psi⁻¹, use 0 if neglected)  

    🔎 If any property is missing, the app automatically uses the value from  
    the **first row of the Production sheet**.

    ---
    ### 2️⃣ Configure settings in the left sidebar

    Once your Excel file is ready:

    - Upload your file using **File Upload**.  
    - Enter the correct **sheet names** if they are different from default.  
    - Select the proper **units**:
        - Np units → STB / MSTB / MMSTB  
        - Gp units → SCF / MMSCF / BSCF  
        - Bg unit → `rb/SCF` or `ft³/SCF` (the app auto-converts ft³/SCF)

    As soon as this is set, the app automatically performs all calculations.

    ---
    ### 3️⃣ Understand the results and plots

    After uploading your file:

    - **Top summary metrics** show:  
        - **N** → Original Oil in Place (MMSTB)  
        - **m** → Gas-cap ratio (dimensionless)  
        - **G** → Gas in place (BSCF)  
        - **R²** → Straight-line fit quality  

    - Use the tabs for deeper insights:
        - **📈 Analysis Plot** – Havlena–Odeh straight-line plot  
        - **🩺 Data QC** – Pressure and GOR checks  
        - **📉 Residuals** – Detect deviations from straight-line behavior  
        - **🔢 Raw Data** – Full calculation table + CSV download  

    ---
    ### 4️⃣ Assumptions

    These are the standard assumptions for this analysis:

    - Single-tank, homogeneous reservoir model  
    - **Gas-cap drive with no water influx** → aquifer term \(W_e = 0\)  
    - Rock and water compressibility (Cf, Cw) and Swc:
        - If given as **0**, their effect is neglected  
        - If given non-zero, pore-volume expansion is included via Efw  
    - PVT properties (Bo, Bg, Rs) represent average reservoir conditions  
    - All production and pressure data are accurate and cumulative  
    """
    )

# ------------------------------------------------------------------
# 3. SIDEBAR (CONTROLS)
# ------------------------------------------------------------------
st.sidebar.image("https://img.icons8.com/fluency/96/oil-industry.png", width=60)
st.sidebar.title("Configuration")

with st.sidebar.expander("📂 **File Upload**", expanded=True):
    uploaded = st.file_uploader("Upload Excel (.xlsx)", type=["xlsx"])
    prod_sheet_name = st.text_input("Production Sheet", value="Production")
    init_sheet_name = st.text_input("Initial Sheet", value="Initial")

with st.sidebar.expander("⚙️ **Units & Settings**", expanded=True):
    np_unit = st.selectbox("Np Unit", ["STB", "MSTB", "MMSTB"], index=2)
    gp_unit = st.selectbox("Gp Unit", ["SCF", "MMSCF", "BSCF"], index=1)
    bg_unit = st.radio("Bg Unit", ["rb/SCF", "ft³/SCF"], index=0)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Methodology:** Havlena–Odeh Straight Line (Gas Cap).\n\n"
    "**Assumption:** No Water Influx ($W_e=0$)."
)

# ------------------------------------------------------------------
# 4. MAIN DASHBOARD
# ------------------------------------------------------------------
st.title("Havlena–Odeh Reservoir Analysis")
st.markdown("### Gas-Cap Material Balance Dashboard")

st.markdown(
    """
**Prepared by:**

- Student 1: Mohammed Alsayyad (ID: 142992)  
- Student 2: Anas Al Siyabi (ID: 139997)  
- Student 3: Saud Al Riyami (ID: 141605)
"""
)

st.markdown(
    """
> 💡 **Quick Start**
>
> 1. Read the **User Guide** below to prepare your Excel file.  
> 2. Use the **left sidebar** to upload the file and set units.  
> 3. Results and plots will appear automatically.
"""
)

# Show guide even before upload
render_user_guide()

if uploaded is None:
    st.warning(
        "⚠️ Once your Excel file is ready, upload it from the left sidebar to start the analysis."
    )
else:
    try:
        xls = pd.ExcelFile(uploaded)
        prod_df = pd.read_excel(xls, sheet_name=prod_sheet_name)
        init_df = pd.read_excel(xls, sheet_name=init_sheet_name)

        # Run Calculation (MATH WITH OPTIONAL COMPRESSIBILITY)
        res = havlena_odeh_analysis(prod_df, init_df, np_unit, gp_unit, bg_unit)

        # ---------------- TOP ROW: EXECUTIVE METRICS ----------------
        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Original Oil in Place (N)", f"{res['N_MMSTB']:,.3f} MMSTB")
        m2.metric("Gas-Cap Ratio (m)", f"{res['m']:,.3f}")
        m3.metric("Original Gas in Place (G)", f"{res['G_BSCF']:,.3f} BSCF")
        m4.metric(
            "Regression Fit (R²)",
            f"{res['r2']:.4f}",
            delta="Target > 0.95" if res["r2"] > 0.95 else "Low Fit",
        )
        st.markdown("---")

        # ---------------- TABS (NO THEORY TAB) ----------------
        tab_main, tab_qc, tab_resid, tab_data = st.tabs(
            ["📈 Analysis Plot", "🩺 Data QC", "📉 Residuals", "🔢 Raw Data"]
        )

        # --- TAB 1: Main Havlena-Odeh Plot (INTERACTIVE) ---
        with tab_main:
            df_reg = res["df_reg"]
            x_data = df_reg["Eg"] / df_reg["Eo_eff"]
            y_data = df_reg["F"] / df_reg["Eo_eff"]

            fig = px.scatter(
                x=x_data,
                y=y_data,
                labels={"x": "Eg / Eo_eff", "y": "F / Eo_eff (bbl)"},
                title="Havlena–Odeh Linear Regression (with optional compressibility)",
            )
            fig.update_traces(
                marker=dict(
                    size=10,
                    color="royalblue",
                    line=dict(width=1, color="DarkSlateGrey"),
                ),
                name="Production Data",
            )

            x_range = np.linspace(x_data.min(), x_data.max(), 100)
            y_pred = res["intercept"] + res["slope"] * x_range

            fig.add_trace(
                go.Scatter(
                    x=x_range,
                    y=y_pred,
                    mode="lines",
                    name=(
                        f'Fit: F/Eo_eff = {res["intercept"]/1e6:.2f}MM '
                        f'+ {res["slope"]/1e6:.2f}MM (Eg/Eo_eff)'
                    ),
                    line=dict(color="firebrick", dash="dash"),
                )
            )

            fig.update_layout(
                height=500, plot_bgcolor="white", hovermode="x unified"
            )
            fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="lightgrey")
            fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="lightgrey")

            st.plotly_chart(fig, use_container_width=True)

            st.success(
                f"**Interpretation:** Y-intercept = N = {res['N_MMSTB']:,.2f} MMSTB. "
                f"Slope = m·N, so m = slope / intercept = **{res['m']:.3f}**."
            )

        # --- TAB 2: Data Quality Control ---
        with tab_qc:
            st.write("**Diagnostics: Production History & PVT Behavior**")
            col_qc1, col_qc2 = st.columns(2)

            with col_qc1:
                fig_p = px.scatter(
                    res["df_full"],
                    x="Np_STB",
                    y="P",
                    title="Reservoir Pressure vs. Cumulative Oil Produced",
                )
                fig_p.update_traces(mode="lines+markers")
                st.plotly_chart(fig_p, use_container_width=True)

            with col_qc2:
                fig_gor = px.scatter(
                    res["df_full"],
                    x="Np_STB",
                    y="Rp",
                    title="Producing GOR (Rp) vs. Cumulative Oil Produced",
                    color_discrete_sequence=["green"],
                )
                fig_gor.update_traces(mode="lines+markers")
                st.plotly_chart(fig_gor, use_container_width=True)

        # --- TAB 3: Residual Analysis ---
        with tab_resid:
            st.write(
                """
            **Why look at residuals?**  
            If the points form a random cloud around zero, the straight-line
            Havlena–Odeh model (with the chosen compressibility settings) is consistent with the data.  
            If they curve or trend, another drive mechanism (for example water influx)
            or wrong assumptions may be present.
            """
            )

            x_res = res["df_reg"]["Eg"] / res["df_reg"]["Eo_eff"]
            y_res = res["df_reg"]["F"] / res["df_reg"]["Eo_eff"]
            y_predicted_points = res["intercept"] + res["slope"] * x_res
            residuals = y_res - y_predicted_points

            fig_res = px.scatter(
                x=x_res,
                y=residuals,
                labels={"x": "Eg / Eo_eff", "y": "Residuals (F/Eo_eff − fit)"},
                title="Regression Residuals Plot",
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="red")
            fig_res.update_layout(plot_bgcolor="white")
            st.plotly_chart(fig_res, use_container_width=True)

        # --- TAB 4: Data Table ---
        with tab_data:
            st.write("Full data set used in the calculations.")
            df_show = res["df_full"][
                [
                    "P",
                    "Np",
                    "Gp",
                    "Bo",
                    "Bg",
                    "Rs",
                    "Np_STB",
                    "Gp_SCF",
                    "Rp",
                    "F",
                    "Eo",
                    "Efw",
                    "Eo_eff",
                    "Eg",
                ]
            ]
            st.dataframe(df_show.style.format("{:.6f}"), use_container_width=True)

            csv = df_show.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Calculated Dataset (CSV)",
                data=csv,
                file_name="Havlena_Odeh_Results.csv",
                mime="text/csv",
            )

    except Exception as e:
        st.error(
            f"An error occurred during calculation. Please check your Excel format. Details: {e}"
        )

# ------------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Developed by Mohammed Alsayyad (142992), Anas Al Siyabi (139997), "
    "and Saud Al Riyami (141605). "
    "Material balance calculations follow the Havlena–Odeh gas-cap methodology "
    "with optional inclusion of rock and water compressibility (no water influx)."
)
