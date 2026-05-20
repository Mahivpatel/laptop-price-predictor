import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).parent
DATA_PATH = ROOT / "laptop_data.csv"
MODEL_PATH = ROOT / "pipe.pkl"
FEATURE_COLUMNS = [
    "Company",
    "TypeName",
    "Ram",
    "Weight",
    "Touchscreen",
    "Ips",
    "ppi",
    "Cpu brand",
    "HDD",
    "SSD",
    "Gpu brand",
    "os",
]


st.set_page_config(
    page_title="Laptop Price Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles():
    st.markdown(
        """
        <style>
            :root {
                --ink: #1f2933;
                --muted: #617080;
                --line: #d9e2ec;
                --paper: #f7fafc;
                --panel: #ffffff;
                --teal: #0f766e;
                --teal-soft: #d9f3ef;
                --amber: #b45309;
                --amber-soft: #fff2d6;
                --rose-soft: #ffe4e6;
            }

            .stApp {
                background:
                    linear-gradient(180deg, #f7fafc 0%, #edf5f3 42%, #f9fafb 100%);
                color: var(--ink);
            }

            div[data-testid="stToolbar"] {
                visibility: hidden;
                height: 0;
            }

            .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
                max-width: 1180px;
            }

            .hero {
                display: grid;
                grid-template-columns: minmax(0, 1.4fr) minmax(280px, .8fr);
                gap: 1.25rem;
                align-items: stretch;
                margin-bottom: 1.3rem;
            }

            .hero-copy {
                padding: 1.4rem 0;
            }

            .eyebrow {
                color: var(--teal);
                font-size: .82rem;
                font-weight: 750;
                letter-spacing: .08em;
                text-transform: uppercase;
                margin-bottom: .65rem;
            }

            .hero h1 {
                color: var(--ink);
                font-size: clamp(2.1rem, 5vw, 4.1rem);
                line-height: 1.02;
                margin: 0;
                letter-spacing: 0;
            }

            .hero p {
                color: var(--muted);
                font-size: 1.05rem;
                line-height: 1.55;
                max-width: 690px;
                margin-top: .85rem;
            }

            .device-visual {
                min-height: 260px;
                border: 1px solid rgba(15, 118, 110, .18);
                border-radius: 8px;
                background:
                    linear-gradient(145deg, rgba(15, 118, 110, .12), rgba(255, 242, 214, .8)),
                    repeating-linear-gradient(90deg, rgba(31, 41, 51, .05) 0 1px, transparent 1px 18px);
                position: relative;
                overflow: hidden;
            }

            .screen {
                position: absolute;
                inset: 38px 32px 76px;
                border-radius: 7px;
                background: #152229;
                border: 6px solid #263740;
                box-shadow: 0 18px 38px rgba(15, 23, 42, .2);
            }

            .screen::before {
                content: "";
                position: absolute;
                inset: 18px;
                background:
                    linear-gradient(90deg, #2dd4bf 0 34%, transparent 34%),
                    linear-gradient(90deg, transparent 0 44%, #f59e0b 44% 64%, transparent 64%),
                    linear-gradient(90deg, transparent 0 72%, #fb7185 72% 100%);
                border-radius: 4px;
                opacity: .78;
            }

            .screen::after {
                content: "";
                position: absolute;
                left: 20px;
                right: 20px;
                bottom: 22px;
                height: 8px;
                background: rgba(255,255,255,.5);
                border-radius: 999px;
            }

            .base {
                position: absolute;
                left: 24px;
                right: 24px;
                bottom: 43px;
                height: 28px;
                border-radius: 3px 3px 12px 12px;
                background: #cbd5df;
                border-top: 4px solid #94a3b8;
            }

            .stat-row {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: .8rem;
                margin: .5rem 0 1.2rem;
            }

            .stat {
                padding: .85rem .95rem;
                border-radius: 8px;
                border: 1px solid var(--line);
                background: rgba(255, 255, 255, .78);
            }

            .stat span {
                display: block;
                color: var(--muted);
                font-size: .78rem;
                margin-bottom: .3rem;
            }

            .stat strong {
                color: var(--ink);
                font-size: 1.05rem;
            }

            .result-box {
                border-radius: 8px;
                padding: 1.1rem 1.2rem;
                background: linear-gradient(135deg, var(--teal-soft), var(--amber-soft));
                border: 1px solid rgba(15, 118, 110, .2);
                margin-top: .4rem;
            }

            .result-label {
                color: var(--muted);
                font-size: .86rem;
                margin-bottom: .25rem;
            }

            .result-price {
                color: var(--ink);
                font-size: clamp(2rem, 4vw, 3rem);
                font-weight: 800;
                letter-spacing: 0;
            }

            .small-note {
                color: var(--muted);
                font-size: .84rem;
                margin-top: .4rem;
            }

            .field-label {
                color: #334155;
                font-size: .88rem;
                font-weight: 650;
                line-height: 1.25;
                margin: .18rem 0 .35rem;
            }

            div.stButton > button,
            div[data-testid="stFormSubmitButton"] > button {
                width: 100%;
                min-height: 3.1rem;
                border-radius: 7px;
                border: 1px solid #0f766e;
                background: #0f766e;
                color: #ffffff !important;
                font-weight: 750;
            }

            div.stButton > button p,
            div.stButton > button span,
            div[data-testid="stFormSubmitButton"] > button p,
            div[data-testid="stFormSubmitButton"] > button span {
                color: #ffffff !important;
            }

            div.stButton > button:hover,
            div.stButton > button:focus,
            div.stButton > button:active,
            div[data-testid="stFormSubmitButton"] > button:hover,
            div[data-testid="stFormSubmitButton"] > button:focus,
            div[data-testid="stFormSubmitButton"] > button:active {
                border-color: #115e59;
                background: #115e59;
                color: #ffffff !important;
            }

            div.stButton > button:hover p,
            div.stButton > button:hover span,
            div.stButton > button:focus p,
            div.stButton > button:focus span,
            div.stButton > button:active p,
            div.stButton > button:active span,
            div[data-testid="stFormSubmitButton"] > button:hover p,
            div[data-testid="stFormSubmitButton"] > button:hover span,
            div[data-testid="stFormSubmitButton"] > button:focus p,
            div[data-testid="stFormSubmitButton"] > button:focus span,
            div[data-testid="stFormSubmitButton"] > button:active p,
            div[data-testid="stFormSubmitButton"] > button:active span {
                color: #ffffff !important;
            }

            div[data-testid="stMetric"] {
                background: rgba(255, 255, 255, .78);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: .75rem .85rem;
            }

            div[data-testid="stMetricLabel"],
            div[data-testid="stMetricLabel"] *,
            div[data-testid="stMetricLabel"] p {
                color: #334155 !important;
            }

            div[data-testid="stMetricValue"],
            div[data-testid="stMetricValue"] *,
            div[data-testid="stMetricValue"] div {
                color: #1f2933 !important;
            }

            @media (max-width: 820px) {
                .hero, .stat-row {
                    grid-template-columns: 1fr;
                }

                .device-visual {
                    min-height: 210px;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_accessibility_patch():
    components.html(
        """
        <script>
            const labelSelector = "label:not([for])";
            const controlSelector = "input, select, textarea, [role='combobox'], [role='switch'], [role='slider']";

            function normalizeId(text, index) {
                const cleaned = (text || "field")
                    .toLowerCase()
                    .replace(/[^a-z0-9]+/g, "-")
                    .replace(/^-|-$/g, "");
                return `field-${cleaned || "input"}-${index}`;
            }

            function controlIsNested(label) {
                return Boolean(label.querySelector(controlSelector));
            }

            function nearestControl(label) {
                const widget = label.closest("[data-testid^='st'], .st-emotion-cache-0");
                const scope = widget && widget.parentElement ? widget.parentElement : label.parentElement;
                return scope ? scope.querySelector(controlSelector) : null;
            }

            function connectLabels() {
                const root = window.parent.document;
                root.querySelectorAll(labelSelector).forEach((label, index) => {
                    if (controlIsNested(label)) return;

                    const control = nearestControl(label);
                    if (!control) return;

                    if (!control.id) {
                        control.id = normalizeId(label.textContent, index);
                    }

                    label.setAttribute("for", control.id);
                    const labelText = label.textContent.trim();
                    if (labelText && !control.getAttribute("aria-label")) {
                        control.setAttribute("aria-label", labelText);
                    }
                });
            }

            connectLabels();
            const observer = new MutationObserver(connectLabels);
            observer.observe(window.parent.document.body, { childList: true, subtree: true });
        </script>
        """,
        height=0,
        width=0,
    )


def make_encoder():
    try:
        return OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    except TypeError:
        return OneHotEncoder(drop="first", sparse=False, handle_unknown="ignore")


def cpu_brand(cpu_text):
    cpu_name = " ".join(str(cpu_text).split()[:3])
    if cpu_name in {"Intel Core i7", "Intel Core i5", "Intel Core i3"}:
        return cpu_name
    if cpu_name.startswith("Intel"):
        return "Other Intel Processor"
    return "AMD Processor"


def grouped_os(os_name):
    if os_name in {"Windows 10", "Windows 7", "Windows 10 S"}:
        return "Windows"
    if os_name in {"macOS", "Mac OS X"}:
        return "Mac"
    return "Others/No OS/Linux"


def parse_resolution(screen_resolution):
    match = re.search(r"(\d+)\s*x\s*(\d+)", str(screen_resolution))
    if not match:
        return 1366, 768
    return int(match.group(1)), int(match.group(2))


def storage_size(memory, storage_type):
    memory = str(memory).replace(".0", "")
    total = 0
    for amount, unit, kind in re.findall(r"(\d+)\s*(GB|TB)\s*([A-Za-z ]+)", memory):
        if storage_type.lower() in kind.lower():
            value = int(amount) * (1024 if unit == "TB" else 1)
            total += value
    return total


@st.cache_data(show_spinner=False)
def load_and_prepare_data():
    raw = pd.read_csv(DATA_PATH)
    df = raw.copy()
    df["Ram"] = df["Ram"].str.replace("GB", "", regex=False).astype("int64")
    df["Weight"] = df["Weight"].str.replace("kg", "", regex=False).astype("float64")
    df["Touchscreen"] = df["ScreenResolution"].str.contains("Touchscreen", case=False).astype("int64")
    df["Ips"] = df["ScreenResolution"].str.contains("IPS", case=False).astype("int64")

    resolution = df["ScreenResolution"].apply(parse_resolution)
    df["x_res"] = resolution.apply(lambda value: value[0])
    df["y_res"] = resolution.apply(lambda value: value[1])
    df["ppi"] = ((df["x_res"] ** 2 + df["y_res"] ** 2) ** 0.5) / df["Inches"]

    df["Cpu brand"] = df["Cpu"].apply(cpu_brand)
    df["Gpu brand"] = df["Gpu"].apply(lambda value: str(value).split()[0])
    df = df[df["Gpu brand"] != "ARM"].copy()
    df["os"] = df["OpSys"].apply(grouped_os)
    df["HDD"] = df["Memory"].apply(lambda value: storage_size(value, "HDD"))
    df["SSD"] = df["Memory"].apply(lambda value: storage_size(value, "SSD"))

    return df[FEATURE_COLUMNS + ["Price"]]


@st.cache_resource(show_spinner=False)
def load_model():
    data = load_and_prepare_data()
    if MODEL_PATH.exists():
        try:
            with MODEL_PATH.open("rb") as model_file:
                return pickle.load(model_file), "Saved model"
        except Exception:
            pass

    step1 = ColumnTransformer(
        transformers=[
            (
                "categorical",
                make_encoder(),
                ["Company", "TypeName", "Cpu brand", "Gpu brand", "os"],
            )
        ],
        remainder="passthrough",
    )
    step2 = RandomForestRegressor(
        n_estimators=220,
        random_state=3,
        max_samples=0.5,
        max_features=0.75,
        max_depth=15,
        n_jobs=1,
    )
    pipe = Pipeline([("step1", step1), ("step2", step2)])
    pipe.fit(data[FEATURE_COLUMNS], np.log(data["Price"]))
    return pipe, "Trained from CSV"


def option_list(data, column):
    values = data[column].dropna().unique().tolist()
    return sorted(values, key=lambda value: str(value))


def format_currency(value):
    return "Rs. {:,.0f}".format(value)


def field_label(text):
    st.markdown(f'<div class="field-label">{text}</div>', unsafe_allow_html=True)


def build_query(
    company,
    type_name,
    ram,
    weight,
    touchscreen,
    ips,
    screen_size,
    resolution,
    cpu,
    hdd,
    ssd,
    gpu,
    os_name,
):
    x_res, y_res = [int(part) for part in resolution.split("x")]
    ppi = ((x_res**2 + y_res**2) ** 0.5) / screen_size
    return pd.DataFrame(
        [
            {
                "Company": company,
                "TypeName": type_name,
                "Ram": ram,
                "Weight": weight,
                "Touchscreen": 1 if touchscreen else 0,
                "Ips": 1 if ips else 0,
                "ppi": ppi,
                "Cpu brand": cpu,
                "HDD": hdd,
                "SSD": ssd,
                "Gpu brand": gpu,
                "os": os_name,
            }
        ],
        columns=FEATURE_COLUMNS,
    )


inject_styles()
inject_accessibility_patch()

data = load_and_prepare_data()
pipe, model_source = load_model()

price_min = data["Price"].min()
price_median = data["Price"].median()
price_max = data["Price"].max()

st.markdown(
    """
    <section class="hero">
        <div class="hero-copy">
            <div class="eyebrow">Regression Project</div>
            <h1>Laptop Price Predictor</h1>
            <p>Choose a laptop configuration and estimate its market price from the trained regression model.</p>
        </div>
        <div class="device-visual" aria-hidden="true">
            <div class="screen"></div>
            <div class="base"></div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="stat-row">
        <div class="stat"><span>Dataset rows</span><strong>{len(data):,}</strong></div>
        <div class="stat"><span>Median price</span><strong>{format_currency(price_median)}</strong></div>
        <div class="stat"><span>Model source</span><strong>{model_source}</strong></div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("prediction_form"):
    left, middle, right = st.columns([1, 1, 1])

    with left:
        field_label("Brand")
        company = st.selectbox(
            "Brand",
            option_list(data, "Company"),
            index=option_list(data, "Company").index("Dell"),
            label_visibility="collapsed",
        )
        field_label("Laptop type")
        type_name = st.selectbox(
            "Laptop type",
            option_list(data, "TypeName"),
            index=option_list(data, "TypeName").index("Notebook"),
            label_visibility="collapsed",
        )
        field_label("CPU")
        cpu = st.selectbox(
            "CPU",
            option_list(data, "Cpu brand"),
            index=option_list(data, "Cpu brand").index("Intel Core i5"),
            label_visibility="collapsed",
        )
        field_label("GPU")
        gpu = st.selectbox(
            "GPU",
            option_list(data, "Gpu brand"),
            index=option_list(data, "Gpu brand").index("Intel"),
            label_visibility="collapsed",
        )

    with middle:
        ram_values = [2, 4, 6, 8, 12, 16, 24, 32, 64]
        field_label("RAM (GB)")
        ram = st.selectbox("RAM (GB)", ram_values, index=ram_values.index(8), label_visibility="collapsed")
        field_label("Weight (kg)")
        weight = st.number_input(
            "Weight (kg)",
            min_value=0.6,
            max_value=5.0,
            value=1.8,
            step=0.1,
            label_visibility="collapsed",
        )
        field_label("Operating system")
        os_name = st.selectbox(
            "Operating system",
            option_list(data, "os"),
            index=option_list(data, "os").index("Windows"),
            label_visibility="collapsed",
        )
        field_label("Touchscreen")
        touchscreen = st.toggle("Touchscreen", value=False, label_visibility="collapsed")

    with right:
        field_label("IPS display")
        ips = st.toggle("IPS display", value=True, label_visibility="collapsed")
        field_label("Screen size (inches)")
        screen_size = st.slider(
            "Screen size (inches)",
            10.0,
            18.0,
            15.6,
            0.1,
            label_visibility="collapsed",
        )
        field_label("Screen resolution")
        resolution = st.selectbox(
            "Screen resolution",
            [
                "1366x768",
                "1440x900",
                "1600x900",
                "1920x1080",
                "2304x1440",
                "2560x1440",
                "2560x1600",
                "2880x1800",
                "3200x1800",
                "3840x2160",
            ],
            index=3,
            label_visibility="collapsed",
        )
        field_label("HDD (GB)")
        hdd = st.selectbox(
            "HDD (GB)",
            [0, 128, 256, 512, 1024, 2048],
            index=4,
            label_visibility="collapsed",
        )
        field_label("SSD (GB)")
        ssd = st.selectbox(
            "SSD (GB)",
            [0, 8, 128, 256, 512, 1024],
            index=3,
            label_visibility="collapsed",
        )

    submitted = st.form_submit_button("Predict price")

if submitted:
    query = build_query(
        company,
        type_name,
        ram,
        weight,
        touchscreen,
        ips,
        screen_size,
        resolution,
        cpu,
        hdd,
        ssd,
        gpu,
        os_name,
    )
    prediction = float(np.exp(pipe.predict(query)[0]))
    prediction = max(price_min * 0.5, min(prediction, price_max * 1.5))

    st.markdown(
        f"""
        <div class="result-box">
            <div class="result-label">Estimated laptop price</div>
            <div class="result-price">{format_currency(prediction)}</div>
            <div class="small-note">Typical dataset range: {format_currency(price_min)} to {format_currency(price_max)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Lowest sample", format_currency(price_min))
    c2.metric("Median sample", format_currency(price_median))
    c3.metric("Highest sample", format_currency(price_max))
