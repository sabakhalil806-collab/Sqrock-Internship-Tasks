import os, re, tempfile
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates
from matplotlib.ticker import FuncFormatter
import gradio as gr
 
import forecast_utils as fu
from forecast_utils import forecast_recursive, evaluate
 
HERE = os.path.dirname(os.path.abspath(__file__))
 
def path(name):
    return os.path.join(HERE, name)
 
 
# ======================================================================
# Load saved artefacts (no training here)
# ======================================================================
 
bundle = joblib.load(path("model_bundle.joblib"))
MODELS = bundle["models"]
FEATURES = bundle["features"]
BEST = bundle["best"]
 
daily = pd.read_csv(
    path("daily_history.csv"),
    parse_dates=["date"],
    index_col="date"
)["sales"]
 
cv = pd.read_csv(path("cv_results.csv"), index_col="model")
 
holdout = pd.read_csv(
    path("holdout_predictions.csv"),
    parse_dates=["date"],
    index_col="date"
)
 
fu.HOLIDAYS = pd.DatetimeIndex(
    pd.read_csv(path("holidays.csv"), parse_dates=["date"])["date"]
)
 
BASELINE = "Seasonal Naive (baseline)"
MODEL_NAMES = list(MODELS)
LAST = daily.index.max()
MAX_DAYS = 90
 
 
# ======================================================================
# Design: colours, number format, charts
# ======================================================================
 
NAVY, BLUE, TEAL, ORANGE = "#3b0764", "#7c3aed", "#059669", "#f59e0b"   # names kept; colours are purple / green / amber
GREEN, RED, GREY, INK = "#16a34a", "#dc2626", "#a8a29e", "#374151"
SOFT = "#c4b5fd"      # light violet for the ordinary bars
 
 
def short(v, decimals=1):
    """12,345,678 -> 12.3M | 12,345 -> 12.3K"""
    a = abs(v)
 
    if a >= 1e6:
        return f"{v / 1e6:.{decimals}f}M"
 
    if a >= 1e3:
        return f"{v / 1e3:.{decimals}f}K"
 
    return f"{v:,.0f}"
 
 
def axis_short(v):
    """Axis labels: 1.2M, 2M, 800K (no rounding of 1.2M to 1M)."""
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:g}M"
    if a >= 1e3:
        return f"{v / 1e3:g}K"
    return f"{v:,.0f}"
 
 
def new_fig(w=10, h=4):
    fig, ax = plt.subplots(figsize=(w, h), facecolor="white")
    return fig, ax
 
 
def style_ax(ax, title=None, subtitle=None):
    ax.set_facecolor("white")
 
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
 
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d6d3d1")
 
    ax.grid(axis="y", color="#e7e5e4", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#57534e", labelsize=9, length=0)
 
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: axis_short(v))
    )
 
    ax.margins(x=0.03)
 
    if title:
        ax.set_title(
            title,
            loc="left",
            fontsize=13,
            fontweight="bold",
            color=NAVY,
            pad=22 if subtitle else 12
        )
 
    if subtitle:
        ax.text(
            0,
            1.03,
            subtitle,
            transform=ax.transAxes,
            fontsize=9,
            color="#57534e",
            va="bottom"
        )
 
 
def finish(fig, dates=True):
    if dates:
        fig.autofmt_xdate(rotation=0, ha="center")
 
    fig.tight_layout()
    plt.close(fig)
 
    return fig
 
 
# ======================================================================
# Design: HTML pieces
# ======================================================================
 
CSS = """
.gradio-container {
    max-width: 1150px !important;
    margin: auto;
    font-family: 'Inter', system-ui, sans-serif;
}
 
.hero {
    background: linear-gradient(135deg, #fce7f3 0%, #ede9fe 50%, #dcfce7 100%);
    border: 2px solid #e9d5ff;
    padding: 30px 32px;
    border-radius: 16px;
    margin-bottom: 14px;
    text-align: center;
}
 
.hero h1 {
    margin: 0 0 8px 0;
    font-size: 30px;
    font-weight: 800;
    color: #3b0764;
}
 
.hero p {
    margin: 0;
    font-size: 14px;
    color: #374151;
}
 
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 16px;
    margin: 8px 0 14px 0;
}
 
.kpi {
    background: #fff;
    border: 1px solid #e7e5e4;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 1px 3px rgba(60,20,90,.08);
}
 
.kpi .label {
    font-size: 11px;
    letter-spacing: .06em;
    text-transform: uppercase;
    color: #57534e;
    font-weight: 600;
}
 
.kpi .value {
    font-size: 30px;
    font-weight: 700;
    color: #3b0764;
    margin: 6px 0 2px 0;
    line-height: 1.1;
}
 
.kpi .sub {
    font-size: 12px;
    color: #57534e;
}
 
.result {
    background: #fff;
    border: 1px solid #e7e5e4;
    border-left: 6px solid #7c3aed;
    border-radius: 14px;
    padding: 20px 24px;
    box-shadow: 0 1px 3px rgba(60,20,90,.08);
}
 
.result .date {
    font-size: 14px;
    color: #57534e;
    font-weight: 600;
}
 
.result .big {
    font-size: 46px;
    font-weight: 800;
    color: #3b0764;
    line-height: 1.1;
    margin: 4px 0;
}
 
.result .what {
    font-size: 14px;
    color: #374151;
}
 
.result .range {
    font-size: 13px;
    color: #57534e;
    margin-top: 8px;
}
 
.notice {
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 14px;
    margin-top: 10px;
}
 
.notice.info {
    background: #f5f3ff;
    border: 1px solid #ddd6fe;
    color: #5b21b6;
}
 
.notice.warn {
    background: #fffbeb;
    border: 1px solid #fde68a;
    color: #92400e;
}
 
.footer {
    text-align: center;
    color: #78716c;
    font-size: 12px;
    margin-top: 18px;
}
"""
 
THEME = gr.themes.Base(
    primary_hue="violet",
    neutral_hue="stone",
    font=[
        gr.themes.GoogleFont("Inter"),
        "system-ui",
        "sans-serif"
    ]
)
 
 
def kpi(label, value, sub="", accent=BLUE, sub_color="#57534e"):
    return (
        f'<div class="kpi" style="border-top: 4px solid {accent}">'
        f'<div class="label">{label}</div>'
        f'<div class="value">{value}</div>'
        f'<div class="sub" style="color:{sub_color}">{sub}</div></div>'
    )
 
 
def kpi_row(cards):
    return '<div class="kpi-grid">' + "".join(cards) + "</div>"
 
 
def notice(text, kind="info"):
    return f'<div class="notice {kind}">{text}</div>'
 
 
HERO = (
    '<div class="hero"><h1>Sales Forecasting System</h1>'
    '<p>Sales analysis, model performance and future predictions for Corporación Favorita stores. '
    'Models were trained once and saved - this app only loads them.</p></div>'
)
 
 
# ======================================================================
# Forecast cache
# ======================================================================
 
_cache = {}
 
 
def full_forecast(model_name):
    """90-day recursive forecast from the last known day (computed once per model)."""
 
    if model_name not in _cache:
        dates = pd.date_range(
            LAST + pd.Timedelta(days=1),
            periods=MAX_DAYS,
            freq="D"
        )
 
        _cache[model_name] = forecast_recursive(
            MODELS[model_name],
            daily,
            dates,
            FEATURES
        )
 
    return _cache[model_name]
 
 
def to_date(x):
    """Accept text, timestamp or datetime from the date picker."""
 
    if x is None or x == "":
        return None
 
    if isinstance(x, (int, float)):
        return pd.Timestamp(x, unit="s").normalize()
 
    return pd.to_datetime(x).normalize()
 
 
# ======================================================================
# Charts
# ======================================================================
 
def forecast_fig(fc, title, band, days_back=60):
    fig, ax = new_fig()
 
    h = daily.iloc[-days_back:]
 
    lo = min(h.min(), (fc - band).min())
    hi = max(h.max(), (fc + band).max())
 
    ylow = max(0, lo - 0.2 * (hi - lo))
    ytop = hi + 0.3 * (hi - lo)
 
    ax.plot(
        h.index,
        h.values,
        color=BLUE,
        linewidth=2,
        label="History"
    )
 
    ax.fill_between(
        h.index,
        h.values,
        ylow,
        color=BLUE,
        alpha=0.08
    )
 
    ax.plot(
        fc.index,
        fc.values,
        color=ORANGE,
        linewidth=2.6,
        label="Forecast"
    )
 
    ax.fill_between(
        fc.index,
        (fc - band).clip(lower=0),
        fc + band,
        color=ORANGE,
        alpha=0.2,
        label="Likely range (± typical error)"
    )
 
    ax.axvline(
        LAST,
        color=GREY,
        linestyle=":",
        linewidth=1.2
    )
 
    ax.scatter(
        [fc.index[-1]],
        [fc.iloc[-1]],
        color=ORANGE,
        s=70,
        zorder=5,
        edgecolor="white",
        linewidth=1.5
    )
 
    ax.annotate(
        f"{fc.iloc[-1]:,.0f}",
        (fc.index[-1], fc.iloc[-1]),
        textcoords="offset points",
        xytext=(0, 14),
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=ORANGE
    )
 
    style_ax(
        ax,
        title,
        f"Forecast starts after {LAST.date()}"
    )
 
    ax.set_ylim(ylow, ytop)
    ax.margins(x=0.07)
 
    ax.legend(
        frameon=False,
        loc="upper left",
        fontsize=9,
        ncol=3
    )
 
    return finish(fig)
 
 
def trend_fig():
    top = daily.idxmax()
 
    fig, ax = new_fig(10, 4.2)
 
    ax.plot(
        daily.index,
        daily.values,
        color=BLUE,
        alpha=0.35,
        linewidth=1,
        label="Daily sales"
    )
 
    ax.fill_between(
        daily.index,
        daily.values,
        color=BLUE,
        alpha=0.06
    )
 
    ax.plot(
        daily.index,
        daily.rolling(30).mean(),
        color=NAVY,
        linewidth=2.6,
        label="30-day average"
    )
 
    ax.scatter(
        [top],
        [daily.max()],
        color=TEAL,
        s=70,
        zorder=5,
        edgecolor="white",
        linewidth=1.5,
        label="Highest day"
    )
 
    ax.annotate(
        f"{top:%d %b %Y}\n{daily.max():,.0f}",
        (top, daily.max()),
        textcoords="offset points",
        xytext=(-12, -4),
        ha="right",
        va="top",
        fontsize=9,
        color=TEAL,
        fontweight="bold"
    )
 
    style_ax(
        ax,
        "Sales trend",
        "Total daily sales across all stores and product families"
    )
 
    ax.set_ylim(0, daily.max() * 1.18)
 
    ax.legend(
        frameon=False,
        loc="upper left",
        fontsize=9,
        ncol=3
    )
 
    return finish(fig)
 
 
def weekday_fig():
    dow = daily.groupby(daily.index.dayofweek).mean()
 
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
 
    colors = [
        TEAL if v == dow.max() else SOFT
        for v in dow.values
    ]
 
    fig, ax = new_fig(5, 3.6)
 
    bars = ax.bar(
        names,
        dow.values,
        color=colors,
        width=0.65
    )
 
    for b, v in zip(bars, dow.values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v,
            short(v),
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK
        )
 
    style_ax(ax, "Average sales by weekday")
 
    return finish(fig, dates=False)
 
 
def monthly_fig():
    monthly = daily.resample("MS").sum()
 
    if not daily.index[-1].is_month_end:
        monthly = monthly.iloc[:-1]
 
    colors = [
        TEAL if v == monthly.max() else SOFT
        for v in monthly.values
    ]
 
    fig, ax = new_fig(5, 3.6)
 
    ax.bar(
        monthly.index,
        monthly.values,
        width=22,
        color=colors
    )
 
    style_ax(ax, "Monthly total sales")
 
    ax.xaxis.set_major_formatter(
        matplotlib.dates.DateFormatter("%b %Y")
    )
 
    ax.xaxis.set_major_locator(
        matplotlib.dates.MonthLocator(
            interval=max(1, len(monthly) // 6)
        )
    )
 
    return finish(fig)
 
 
def performance_fig(model_name):
    y = holdout["actual"]
    p = holdout[model_name]
 
    fig, ax = new_fig()
 
    ax.fill_between(
        y.index,
        y.values,
        p.values,
        color=BLUE,
        alpha=0.12,
        label="Error"
    )
 
    ax.plot(
        y.index,
        y.values,
        color=NAVY,
        linewidth=2.8,
        label="Actual"
    )
 
    ax.plot(
        p.index,
        p.values,
        color=BLUE,
        linestyle="--",
        linewidth=2.2,
        label=model_name
    )
 
    if BASELINE in holdout.columns and model_name != BASELINE:
        ax.plot(
            holdout.index,
            holdout[BASELINE],
            color=GREY,
            linestyle=":",
            linewidth=1.8,
            label="Seasonal naive baseline"
        )
 
    style_ax(
        ax,
        "Actual vs predicted",
        "Most recent 30 days, never seen by the model during training"
    )
 
    lo = min(y.min(), p.min())
    hi = max(y.max(), p.max())
 
    ax.set_ylim(
        max(0, lo - 0.15 * (hi - lo)),
        hi + 0.5 * (hi - lo)
    )
 
    ax.legend(
        frameon=False,
        loc="upper left",
        fontsize=9,
        ncol=2
    )
 
    return finish(fig)
 
 
# ======================================================================
# Tab 1: Dashboard
# ======================================================================
 
def dashboard_cards():
    top = daily.idxmax()
 
    recent = daily.iloc[-30:].sum()
    prev = daily.iloc[-60:-30].sum()
 
    growth = (recent / prev - 1) * 100
 
    arrow, col = ("▲", GREEN) if growth >= 0 else ("▼", RED)
 
    return kpi_row([
        kpi(
            "Total historical sales",
            short(daily.sum(), 2),
            f"{len(daily):,} days · {daily.index.min().date()} to {LAST.date()}",
            BLUE
        ),
 
        kpi(
            "Average daily sales",
            f"{daily.mean():,.0f}",
            "per day, all stores",
            TEAL
        ),
 
        kpi(
            "Highest sales day",
            short(daily.max(), 1),
            f"{top:%A, %d %b %Y}",
            ORANGE
        ),
 
        kpi(
            "Last 30 days",
            short(recent, 2),
            f"{arrow} {abs(growth):.1f}% vs previous 30 days",
            NAVY,
            col
        )
    ])
 
 
# ======================================================================
# Tab 2: Prediction for one date
# ======================================================================
 
def predict_sales(date_value, model_name):
    d = to_date(date_value)
 
    if d is None:
        return notice("Please select a date.", "warn"), None
 
    if d <= LAST:
        if d >= daily.index.min():
            return notice(
                f"<b>{d.date()}</b> is already in the historical data. "
                f"Actual sales: <b>{daily.loc[d]:,.0f}</b>. "
                f"Pick a date after <b>{LAST.date()}</b> to get a forecast."
            ), None
 
        return notice(
            f"No data before {daily.index.min().date()}. "
            f"Pick a date after {LAST.date()}.",
            "warn"
        ), None
 
    n = (d - LAST).days
 
    if n > MAX_DAYS:
        return notice(
            f"Please choose a date within {MAX_DAYS} days of the last data point "
            f"(latest allowed: {(LAST + pd.Timedelta(days=MAX_DAYS)).date()}).",
            "warn"
        ), None
 
    fc = full_forecast(model_name).iloc[:n]
 
    mae = float(cv.loc[model_name, "MAE"])
    value = fc.iloc[-1]
 
    html = (
        f'<div class="result"><div class="date">{d:%A, %d %B %Y}</div>'
        f'<div class="big">{value:,.0f}</div>'
        f'<div class="what">Predicted sales · {model_name}</div>'
        f'<div class="range">Likely range: {max(value - mae, 0):,.0f} to {value + mae:,.0f} '
        f'(± typical daily error) · {n} day(s) after the last data point</div></div>'
    )
 
    if n > 30:
        html += notice(
            "Forecasts more than 30 days ahead are less reliable, "
            "because errors build up day by day.",
            "warn"
        )
 
    return html, forecast_fig(
        fc,
        f"Forecast up to {d.date()}",
        mae
    )
 
 
# ======================================================================
# Tab 3: Model performance
# ======================================================================
 
def show_performance(model_name):
    h = evaluate(
        holdout["actual"],
        holdout[model_name]
    )
 
    cards = kpi_row([
        kpi(
            "MAE · last 30 days",
            f"{h['MAE']:,.0f}",
            "average error per day",
            BLUE
        ),
 
        kpi(
            "RMSE · last 30 days",
            f"{h['RMSE']:,.0f}",
            "punishes big misses more",
            TEAL
        ),
 
        kpi(
            "MAE · 5 test windows",
            f"{cv.loc[model_name, 'MAE']:,.0f}",
            "more reliable average",
            ORANGE
        ),
 
        kpi(
            "RMSE · 5 test windows",
            f"{cv.loc[model_name, 'RMSE']:,.0f}",
            "used to pick the best model",
            NAVY
        )
    ])
 
    return cards, performance_fig(model_name)
 
 
def comparison_table():
    t = cv.reset_index().rename(
        columns={"model": "Model"}
    )
 
    return t.round(2)
 
 
# ======================================================================
# Tab 4: Future forecast + CSV download
# ======================================================================
 
def future_forecast(model_name, horizon):
    horizon = int(horizon)
 
    fc = full_forecast(model_name).iloc[:horizon]
 
    fig = forecast_fig(
        fc,
        f"Next {horizon} days",
        float(cv.loc[model_name, "MAE"]),
        days_back=90
    )
 
    peak = fc.idxmax()
 
    cards = kpi_row([
        kpi(
            "Total predicted sales",
            short(fc.sum(), 2),
            f"{fc.index[0]:%d %b} to {fc.index[-1]:%d %b %Y}",
            BLUE
        ),
 
        kpi(
            "Average per day",
            f"{fc.mean():,.0f}",
            model_name,
            TEAL
        ),
 
        kpi(
            "Highest predicted day",
            short(fc.max(), 1),
            f"{peak:%A, %d %b}",
            ORANGE
        )
    ])
 
    table = pd.DataFrame({
        "date": fc.index.strftime("%Y-%m-%d"),
        "predicted_sales": fc.round(0).values
    })
 
    safe = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        model_name
    ).strip("_")
 
    csv_path = os.path.join(
        tempfile.gettempdir(),
        f"forecast_{horizon}d_{safe}.csv"
    )
 
    table.to_csv(csv_path, index=False)
 
    return cards, fig, table, csv_path
 
 
# ======================================================================
# User interface
# ======================================================================
 
with gr.Blocks(
    title="Sales Forecasting System",
    theme=THEME,
    css=CSS
) as demo:
 
    gr.HTML(HERO)
 
    with gr.Tabs():
 
        # --------------------------------------------------------------
        # Dashboard
        # --------------------------------------------------------------
 
        with gr.Tab("Dashboard"):
 
            gr.HTML(dashboard_cards())
 
            gr.Plot(
                value=trend_fig(),
                show_label=False,
                format="png"
            )
 
            with gr.Row():
 
                gr.Plot(
                    value=weekday_fig(),
                    show_label=False,
                    format="png"
                )
 
                gr.Plot(
                    value=monthly_fig(),
                    show_label=False,
                    format="png"
                )
 
 
        # --------------------------------------------------------------
        # Sales Prediction
        # --------------------------------------------------------------
 
        with gr.Tab("Sales Prediction"):
 
            gr.Markdown(
                "Choose a future date and a model, then click **Predict Sales**."
            )
 
            with gr.Row():
 
                date_in = gr.DateTime(
                    value=str((LAST + pd.Timedelta(days=1)).date()),
                    include_time=False,
                    type="string",
                    label="Future date"
                )
 
                model_in = gr.Dropdown(
                    MODEL_NAMES,
                    value=BEST,
                    label="Model"
                )
 
            btn_pred = gr.Button(
                "Predict Sales",
                variant="primary",
                size="lg"
            )
 
            pred_html = gr.HTML()
 
            pred_plot = gr.Plot(
                show_label=False,
                format="png"
            )
 
            btn_pred.click(
                predict_sales,
                [date_in, model_in],
                [pred_html, pred_plot]
            )
 
            demo.load(
                predict_sales,
                [date_in, model_in],
                [pred_html, pred_plot]
            )
 
 
        # --------------------------------------------------------------
        # Model Performance
        # --------------------------------------------------------------
 
        with gr.Tab("Model Performance"):
 
            perf_model = gr.Dropdown(
                MODEL_NAMES,
                value=BEST,
                label="Model"
            )
 
            perf_html = gr.HTML()
 
            perf_plot = gr.Plot(
                show_label=False,
                format="png"
            )
 
            perf_model.change(
                show_performance,
                perf_model,
                [perf_html, perf_plot]
            )
 
            demo.load(
                show_performance,
                perf_model,
                [perf_html, perf_plot]
            )
 
            gr.Markdown(
                "### All models compared\nAverage of 5 test windows. Lower is better."
            )
 
            gr.Dataframe(
                value=comparison_table(),
                interactive=False
            )
 
 
        # --------------------------------------------------------------
        # Future Forecast
        # --------------------------------------------------------------
 
        with gr.Tab("Future Forecast"):
 
            with gr.Row():
 
                fut_model = gr.Dropdown(
                    MODEL_NAMES,
                    value=BEST,
                    label="Model"
                )
 
                fut_days = gr.Radio(
                    [7, 30],
                    value=7,
                    label="Forecast horizon (days)"
                )
 
            btn_fut = gr.Button(
                "Forecast",
                variant="primary",
                size="lg"
            )
 
            fut_html = gr.HTML()
 
            fut_plot = gr.Plot(
                show_label=False,
                format="png"
            )
 
            fut_tbl = gr.Dataframe(
                label="Daily predictions",
                interactive=False
            )
 
            fut_file = gr.File(
                label="Download predictions (CSV)"
            )
 
            outs = [
                fut_html,
                fut_plot,
                fut_tbl,
                fut_file
            ]
 
            btn_fut.click(
                future_forecast,
                [fut_model, fut_days],
                outs
            )
 
            demo.load(
                future_forecast,
                [fut_model, fut_days],
                outs
            )
 
    gr.HTML(
        '<div class="footer">Built with Python, scikit-learn, XGBoost, LightGBM, statsmodels and Gradio</div>'
    )
 
 
if __name__ == "__main__":
    demo.launch()