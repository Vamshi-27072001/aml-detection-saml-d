"""
Generate a single-image LinkedIn-ready dashboard for the AML project.
Run:  python make_linkedin_dashboard.py
Output: outputs/linkedin_dashboard.png  (1920x1080, dark theme)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

# ---- Palette ----------------------------------------------------------------
NAVY        = "#0d1b2a"   # page background
PANEL       = "#13243d"   # chart panels / cards
PANEL_EDGE  = "#1f3358"   # subtle card border
PILL_BG     = "#1a2c4a"
AMBER       = "#f5a623"   # primary data
GREEN       = "#4caf50"   # positive / high
RED         = "#e53935"   # alert / low
WHITE       = "#ffffff"
MUTED       = "#9aa8bd"   # secondary labels
GRID        = "#22365a"

# Pick a clean sans-serif if available.
plt.rcParams.update({
    "figure.facecolor": NAVY,
    "axes.facecolor":   PANEL,
    "axes.edgecolor":   PANEL_EDGE,
    "axes.linewidth":   0.8,
    "axes.labelcolor":  MUTED,
    "xtick.color":      MUTED,
    "ytick.color":      MUTED,
    "text.color":       WHITE,
    "font.family":      ["Segoe UI", "DejaVu Sans"],
    "font.size":        8,
    "axes.titlesize":   10,
    "axes.titleweight": "600",
    "axes.titlecolor":  WHITE,
    "axes.titlepad":    8,
    "axes.grid":        True,
    "grid.color":       GRID,
    "grid.linewidth":   0.6,
    "grid.alpha":       0.55,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
})

# Spec font sizes (px -> pt at dpi=100 ; pt = px * 0.72)
FS_TITLE      = 28 * 0.72   # 20.16
FS_SUBPILL    = 11 * 0.72   # 7.92
FS_AUTHOR     = 13 * 0.72   # 9.36
FS_META       = 11 * 0.72
FS_KPI_LABEL  = 11 * 0.72
FS_KPI_VALUE  = 32 * 0.72   # 23.04
FS_KPI_SUB    = 10.5 * 0.72
FS_CHART_TITLE= 14 * 0.72   # 10.08
FS_AXIS       = 11 * 0.72
FS_AXIS_TICK  = 10.5 * 0.72
FS_LEGEND     = 10.5 * 0.72
FS_DATA_LABEL = 10 * 0.72
FS_FOOTER     = 10 * 0.72


# ---- Helpers ----------------------------------------------------------------
def add_panel(fig, rect, *, fill=PANEL, edge=PANEL_EDGE, lw=0.8, radius=0.012,
              zorder=-10):
    """Draw a rounded background panel in figure coords. rect = [x, y, w, h].

    Default zorder is negative so panels render BEHIND axes — matplotlib's
    Figure.get_children() lists axes before fig.patches, so an equal-zorder
    patch will paint OVER the axes contents.
    """
    x, y, w, h = rect
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        transform=fig.transFigure,
        facecolor=fill, edgecolor=edge, linewidth=lw,
        zorder=zorder,
    )
    fig.patches.append(box)


def add_pill(fig, x, y, text, *, pad_x=0.010, pad_y=0.008,
             fill=PILL_BG, edge=PANEL_EDGE, color=WHITE, fontsize=FS_SUBPILL):
    """Render a pill badge at (x, y) figure coords (left edge baseline)."""
    # Approximate width from text length (matplotlib doesn't give us a clean width
    # in fig coords without rendering, so we estimate).
    ch_w = 0.0048  # avg char width in fig units at this font size
    w = max(0.04, len(text) * ch_w + pad_x * 2)
    h = 0.026
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=fill, edgecolor=edge, linewidth=0.8,
        zorder=1,
    )
    fig.patches.append(box)
    fig.text(x + w / 2, y + h / 2, text,
             ha="center", va="center", color=color,
             fontsize=fontsize, fontweight="600", zorder=2)
    return w


def kpi_card(fig, rect, label, value, sub, *, value_color=WHITE):
    """Render a KPI card at the given figure-coord rect."""
    add_panel(fig, rect, radius=0.010)
    x, y, w, h = rect
    cx = x + w / 2
    # label (top)
    fig.text(cx, y + h * 0.78, label.upper(),
             ha="center", va="center",
             color=MUTED, fontsize=FS_KPI_LABEL, fontweight="600")
    # value (middle)
    fig.text(cx, y + h * 0.50, value,
             ha="center", va="center",
             color=value_color, fontsize=FS_KPI_VALUE, fontweight="700")
    # sub (bottom)
    fig.text(cx, y + h * 0.22, sub,
             ha="center", va="center",
             color=MUTED, fontsize=FS_KPI_SUB)


def style_axes(ax, *, title=None, xlabel=None, ylabel=None,
               grid_axis="y", show_spines=("bottom", "left")):
    if title:
        ax.set_title(title, color=WHITE, fontsize=FS_CHART_TITLE,
                     fontweight="600", loc="left", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=FS_AXIS)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=FS_AXIS)
    ax.tick_params(axis="both", which="both", labelsize=FS_AXIS_TICK,
                   colors=MUTED, length=0, pad=4)
    for name, spine in ax.spines.items():
        if name in show_spines:
            spine.set_visible(True)
            spine.set_color(PANEL_EDGE)
            spine.set_linewidth(0.8)
        else:
            spine.set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis == "y":
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, alpha=0.55)
        ax.xaxis.grid(False)
    elif grid_axis == "x":
        ax.xaxis.grid(True, color=GRID, linewidth=0.6, alpha=0.55)
        ax.yaxis.grid(False)
    elif grid_axis == "both":
        ax.grid(True, color=GRID, linewidth=0.6, alpha=0.55)
    else:
        ax.grid(False)


# ---- Main -------------------------------------------------------------------
def main():
    df = pd.read_parquet(OUT / "scored_test.parquet")
    df["Date"] = pd.to_datetime(df["Date"])
    df["risk_score_100"] = (df["score_ens"] * 100).clip(0, 100)

    metrics = pd.read_csv(OUT / "metrics.csv")
    typ = (pd.read_csv(OUT / "typology_recall.csv")
             .dropna(subset=["recall_at_thr"])
             .sort_values("recall_at_thr", ascending=True))

    reviewed  = len(df)
    flagged   = int(df.pred_at_thr.sum())
    confirmed = int(df.Is_laundering.sum())
    fpr = ((df.pred_at_thr == 1) & (df.Is_laundering == 0)).sum() / max(
        (df.Is_laundering == 0).sum(), 1)

    def m(model, metric):
        return float(metrics.query("model==@model and metric==@metric").value.iloc[0])

    pr_auc_xgb = m("XGBoost", "PR_AUC")
    recall_op  = m("Operating", "recall_at_thr")
    alert_red  = m("Operating", "alert_reduction_pct")

    # ---- Figure: exactly 1920x1080 px ---------------------------------------
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(NAVY)

    # Page margins (figure coords)
    L, R = 0.018, 0.982
    W = R - L
    # 8px grid on 1080 = 0.0074  ;  24px gap = 0.0222 ;  16px padding = 0.0148

    # ===== Header zone =======================================================
    # Title
    fig.text(L, 0.945, "AML Detection — SAML-D",
             color=WHITE, fontsize=FS_TITLE, fontweight="700",
             ha="left", va="center")
    # Author block (right)
    fig.text(R, 0.955, "Vamshi Yadav",
             color=WHITE, fontsize=FS_AUTHOR, fontweight="700",
             ha="right", va="center")
    fig.text(R, 0.928, "github.com/vamshi  ·  AML triage pipeline",
             color=MUTED, fontsize=FS_META, ha="right", va="center")

    # Pill badges (subtitle)
    pills = [
        "Gradient-boosted ensemble",
        "500K stratified sample",
        "17 laundering typologies",
    ]
    px = L
    py = 0.892
    for p in pills:
        w = add_pill(fig, px, py, p)
        px += w + 0.010

    # ===== KPI row ===========================================================
    kpi_specs = [
        ("Transactions Reviewed", f"{reviewed:,}",      "Holdout test set",                       WHITE),
        ("Flagged Alerts",        f"{flagged:,}",       f"{alert_red:.1f}% fewer vs $5K rule",    AMBER),
        ("Confirmed Laundering",  f"{confirmed:,}",     "Ground-truth positives",                 RED),
        ("XGBoost PR-AUC",        f"{pr_auc_xgb:.3f}",  "Primary model",                          AMBER),
        ("Recall @ Threshold",    f"{recall_op*100:.1f}%", "Operating point",                     GREEN),
        ("False Positive Rate",   f"{fpr*100:.2f}%",    "On holdout",                             GREEN),
    ]
    n_kpi = len(kpi_specs)
    kpi_y = 0.735
    kpi_h = 0.135
    gap   = 0.0095   # ~10px between cards
    card_w = (W - gap * (n_kpi - 1)) / n_kpi
    for i, (lbl, val, sub, vc) in enumerate(kpi_specs):
        cx = L + i * (card_w + gap)
        kpi_card(fig, [cx, kpi_y, card_w, kpi_h], lbl, val, sub, value_color=vc)

    # ===== Charts row 1 (3 columns) ==========================================
    row1_y = 0.40
    row1_h = 0.295
    col_gap = 0.014
    col_w = (W - col_gap * 2) / 3
    inner_pad_x = 0.014   # inside-panel padding in fig coords
    inner_pad_y_top = 0.045  # leaves room for title
    inner_pad_y_bot = 0.040

    panels_row1 = []
    for i in range(3):
        px = L + i * (col_w + col_gap)
        add_panel(fig, [px, row1_y, col_w, row1_h], radius=0.010)
        ax_rect = [
            px + inner_pad_x,
            row1_y + inner_pad_y_bot,
            col_w - inner_pad_x * 2,
            row1_h - inner_pad_y_top - inner_pad_y_bot,
        ]
        ax = fig.add_axes(ax_rect)
        ax.set_facecolor(PANEL)
        panels_row1.append((ax, px, row1_y, col_w, row1_h))

    # ---- 1. Risk Score Distribution (log y histogram) -----------------------
    ax, px, py_, pw, ph = panels_row1[0]
    ax.hist(df.risk_score_100, bins=50, color=AMBER, edgecolor=NAVY, linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    style_axes(ax, xlabel="Risk score (0–100)", ylabel="Transactions (log)",
               grid_axis="y")
    # Numbered chart title (drawn on panel, not axes, so it sits above plot)
    fig.text(px + inner_pad_x, py_ + ph - 0.022,
             "1.  Risk Score Distribution",
             color=WHITE, fontsize=FS_CHART_TITLE, fontweight="600",
             ha="left", va="center")
    fig.text(px + pw - inner_pad_x, py_ + ph - 0.022,
             "log y", color=MUTED, fontsize=FS_AXIS,
             ha="right", va="center")

    # ---- 2. Alert Volume Over Time (dual area) ------------------------------
    ax, px, py_, pw, ph = panels_row1[1]
    monthly = (df.set_index("Date")
                 .resample("MS")
                 .agg(flagged=("pred_at_thr", "sum"),
                      confirmed=("Is_laundering", "sum"))
                 .reset_index())
    ax.fill_between(monthly.Date, monthly.flagged, color=AMBER, alpha=0.55,
                    linewidth=0, label="Flagged")
    ax.plot(monthly.Date, monthly.flagged, color=AMBER, linewidth=1.2)
    ax.fill_between(monthly.Date, monthly.confirmed, color=RED, alpha=0.80,
                    linewidth=0, label="Confirmed laundering")
    ax.plot(monthly.Date, monthly.confirmed, color=RED, linewidth=1.2)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    style_axes(ax, xlabel="Month", ylabel="Alert count", grid_axis="y")
    leg = ax.legend(loc="upper left", facecolor=PILL_BG, edgecolor=PANEL_EDGE,
                    labelcolor=WHITE, fontsize=FS_LEGEND, frameon=True,
                    framealpha=0.95, borderpad=0.6)
    for t in leg.get_texts():
        t.set_color(WHITE)
    fig.text(px + inner_pad_x, py_ + ph - 0.022,
             "2.  Alert Volume Over Time",
             color=WHITE, fontsize=FS_CHART_TITLE, fontweight="600",
             ha="left", va="center")

    # ---- 3. Model Comparison (grouped bars) ---------------------------------
    ax, px, py_, pw, ph = panels_row1[2]
    models = ["LogReg", "XGBoost", "LightGBM", "Ensemble"]
    pr  = [m(mod, "PR_AUC")  for mod in models]
    roc = [m(mod, "ROC_AUC") for mod in models]
    xs = np.arange(len(models))
    bw = 0.36
    b1 = ax.bar(xs - bw/2, pr,  width=bw, color=AMBER, label="PR-AUC",
                edgecolor="none")
    b2 = ax.bar(xs + bw/2, roc, width=bw, color=GREEN, label="ROC-AUC",
                edgecolor="none")
    ax.set_xticks(xs)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.12)
    style_axes(ax, xlabel="Model", ylabel="Score", grid_axis="y")
    for bars, vals in [(b1, pr), (b2, roc)]:
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width()/2, v + 0.02,
                    f"{v:.2f}", ha="center", va="bottom",
                    fontsize=FS_DATA_LABEL, color=WHITE, fontweight="600")
    leg = ax.legend(loc="upper left", facecolor=PILL_BG, edgecolor=PANEL_EDGE,
                    labelcolor=WHITE, fontsize=FS_LEGEND, frameon=True,
                    framealpha=0.95, borderpad=0.6, ncol=2)
    for t in leg.get_texts():
        t.set_color(WHITE)
    fig.text(px + inner_pad_x, py_ + ph - 0.022,
             "3.  Model Comparison",
             color=WHITE, fontsize=FS_CHART_TITLE, fontweight="600",
             ha="left", va="center")

    # ===== Charts row 2 (2 columns) ==========================================
    row2_y = 0.075
    row2_h = 0.295
    col2_gap = 0.014
    col2_w = (W - col2_gap) / 2
    inner_pad_x2 = 0.014
    inner_pad_l2 = 0.115   # extra left pad for typology / corridor labels
    inner_pad_y_top2 = 0.045
    inner_pad_y_bot2 = 0.045

    panels_row2 = []
    for i in range(2):
        px = L + i * (col2_w + col2_gap)
        add_panel(fig, [px, row2_y, col2_w, row2_h], radius=0.010)
        ax_rect = [
            px + inner_pad_l2,
            row2_y + inner_pad_y_bot2,
            col2_w - inner_pad_l2 - inner_pad_x2 - 0.030,  # right room for value labels
            row2_h - inner_pad_y_top2 - inner_pad_y_bot2,
        ]
        ax = fig.add_axes(ax_rect)
        ax.set_facecolor(PANEL)
        panels_row2.append((ax, px, row2_y, col2_w, row2_h))

    # ---- 4. Recall by Laundering Typology -----------------------------------
    ax, px, py_, pw, ph = panels_row2[0]
    colors = [GREEN if r >= 0.85 else AMBER if r >= 0.60 else RED
              for r in typ.recall_at_thr]
    bars = ax.barh(typ.typology, typ.recall_at_thr, color=colors,
                   edgecolor="none", height=0.72)
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    style_axes(ax, xlabel="Recall at operating threshold", ylabel=None,
               grid_axis="x")
    ax.tick_params(axis="y", labelsize=FS_AXIS_TICK, colors=WHITE)
    for rect, r, n in zip(bars, typ.recall_at_thr, typ.n_positive):
        ax.text(r + 0.012, rect.get_y() + rect.get_height()/2,
                f"{r*100:.0f}%  (n={int(n)})",
                va="center", ha="left",
                fontsize=FS_DATA_LABEL, color=WHITE)
    fig.text(px + inner_pad_x2, py_ + ph - 0.022,
             "4.  Recall by Laundering Typology",
             color=WHITE, fontsize=FS_CHART_TITLE, fontweight="600",
             ha="left", va="center")
    # Inline color legend (top-right of panel)
    legend_items = [(GREEN, "≥ 85%"), (AMBER, "60–85%"), (RED, "< 60%")]
    lx = px + pw - inner_pad_x2
    ly = py_ + ph - 0.022
    for color, label in reversed(legend_items):
        fig.text(lx, ly, label, color=MUTED, fontsize=FS_LEGEND,
                 ha="right", va="center")
        approx_w = len(label) * 0.0048 + 0.006
        lx -= approx_w
        sw = FancyBboxPatch((lx - 0.012, ly - 0.007), 0.010, 0.014,
                            boxstyle="round,pad=0,rounding_size=0.003",
                            transform=fig.transFigure,
                            facecolor=color, edgecolor="none", zorder=2)
        fig.patches.append(sw)
        lx -= 0.018

    # ---- 5. Top Alert Corridors --------------------------------------------
    ax, px, py_, pw, ph = panels_row2[1]
    corridor = (df[df.pred_at_thr == 1]
                .groupby(["Sender_bank_location", "Receiver_bank_location"])
                .size().reset_index(name="alerts")
                .sort_values("alerts", ascending=False).head(12))
    corridor["label"] = (corridor.Sender_bank_location.astype(str) + "  →  "
                         + corridor.Receiver_bank_location.astype(str))
    # ascending order so the largest bar is at the top
    labels_top = corridor.label[::-1].tolist()
    values_top = corridor.alerts[::-1].tolist()
    max_v = max(values_top) if values_top else 1
    bar_colors = [AMBER if v < max_v else RED for v in values_top]
    bars = ax.barh(labels_top, values_top, color=bar_colors,
                   edgecolor="none", height=0.72)
    ax.set_xlim(0, max_v * 1.18)
    style_axes(ax, xlabel="Flagged alerts", ylabel=None, grid_axis="x")
    ax.tick_params(axis="y", labelsize=FS_AXIS_TICK, colors=WHITE)
    for rect, v in zip(bars, values_top):
        ax.text(v + max_v * 0.012, rect.get_y() + rect.get_height()/2,
                f"{int(v):,}", va="center", ha="left",
                fontsize=FS_DATA_LABEL, color=WHITE)
    fig.text(px + inner_pad_x2, py_ + ph - 0.022,
             "5.  Top Alert Corridors",
             color=WHITE, fontsize=FS_CHART_TITLE, fontweight="600",
             ha="left", va="center")
    fig.text(px + pw - inner_pad_x2, py_ + ph - 0.022,
             "sender → receiver", color=MUTED, fontsize=FS_LEGEND,
             ha="right", va="center")

    # ===== Footer ============================================================
    footer_text = (
        "Stack:  Python  ·  XGBoost / LightGBM  ·  NetworkX  ·  IsolationForest  ·  "
        "SHAP  ·  Streamlit        "
        f"Headline:  {alert_red:.1f}% fewer alerts vs $5K rule  @  "
        f"{recall_op*100:.1f}% recall        "
        "Impact:  ~336 investigator-hours saved"
    )
    fig.text(0.5, 0.030, footer_text,
             ha="center", va="center",
             color=MUTED, fontsize=FS_FOOTER)

    # ---- Save (no bbox_inches so we keep exact 1920x1080) -------------------
    out_path = OUT / "linkedin_dashboard.png"
    fig.savefig(out_path, facecolor=NAVY, dpi=100)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
