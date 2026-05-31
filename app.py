import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    import akshare as ak
except Exception:
    ak = None

APP_DIR = Path(__file__).parent
POOL_PATH = APP_DIR / "stock_pool.csv"

st.set_page_config(page_title="AI产业链估值监测表", layout="wide")


def _to_num(s):
    if pd.isna(s):
        return np.nan
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).replace("%", "").replace(",", "").replace("--", "").strip()
    if s == "":
        return np.nan
    try:
        return float(s)
    except Exception:
        return np.nan


@st.cache_data(ttl=20)
def load_realtime_quotes():
    """Fetch A-share realtime quote from Eastmoney via AkShare."""
    if ak is None:
        raise RuntimeError("未安装 akshare，请先运行：pip install -r requirements.txt")
    df = ak.stock_zh_a_spot_em()
    rename = {
        "代码": "code",
        "名称": "rt_name",
        "最新价": "price",
        "涨跌幅": "pct_chg",
        "涨跌额": "chg_amt",
        "成交量": "volume_lot",
        "成交额": "turnover_yuan",
        "振幅": "amplitude",
        "最高": "high",
        "最低": "low",
        "今开": "open",
        "昨收": "pre_close",
        "量比": "volume_ratio",
        "换手率": "turnover_rate",
        "市盈率-动态": "pe_dynamic",
        "市净率": "pb",
        "总市值": "market_cap_yuan",
        "流通市值": "float_market_cap_yuan",
        "年初至今涨跌幅": "ytd_pct",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    df["code"] = df["code"].astype(str).str.zfill(6)
    for c in ["price", "pct_chg", "turnover_yuan", "pe_dynamic", "pb", "market_cap_yuan", "ytd_pct", "volume_ratio", "turnover_rate"]:
        if c in df.columns:
            df[c] = df[c].apply(_to_num)
    if "market_cap_yuan" in df.columns:
        df["market_cap_billion"] = df["market_cap_yuan"] / 1e8
    if "turnover_yuan" in df.columns:
        df["turnover_billion"] = df["turnover_yuan"] / 1e8
    return df


def load_pool():
    if not POOL_PATH.exists():
        st.error("找不到 stock_pool.csv")
        st.stop()
    pool = pd.read_csv(POOL_PATH, dtype={"code": str})
    pool["code"] = pool["code"].astype(str).str.zfill(6)
    # remove exact duplicates but allow same stock in different sector only if desired; keep first for normal table
    return pool


def calculate_scores(df):
    df = df.copy()
    for c in ["net_profit_2026e_billion", "net_profit_2027e_billion", "eps_2026e", "eps_2027e"]:
        if c in df.columns:
            df[c] = df[c].apply(_to_num)

    # Forward PE from market cap and expected net profit, if forecast exists.
    df["pe_2026e"] = np.where(df["net_profit_2026e_billion"] > 0, df["market_cap_billion"] / df["net_profit_2026e_billion"], np.nan)
    df["pe_2027e"] = np.where(df["net_profit_2027e_billion"] > 0, df["market_cap_billion"] / df["net_profit_2027e_billion"], np.nan)
    df["profit_growth_27_vs_26"] = np.where(
        df["net_profit_2026e_billion"] > 0,
        (df["net_profit_2027e_billion"] / df["net_profit_2026e_billion"] - 1) * 100,
        np.nan,
    )
    df["peg_2026e"] = np.where(df["profit_growth_27_vs_26"] > 0, df["pe_2026e"] / df["profit_growth_27_vs_26"], np.nan)

    # Simple strength score: intraday change + turnover + YTD.
    pct_rank = df["pct_chg"].rank(pct=True).fillna(0.5) * 100
    turn_rank = df["turnover_billion"].rank(pct=True).fillna(0.5) * 100
    ytd_rank = df["ytd_pct"].rank(pct=True).fillna(0.5) * 100 if "ytd_pct" in df else 50
    df["strength_score"] = (pct_rank * 0.45 + turn_rank * 0.35 + ytd_rank * 0.20).round(1)

    def signal(row):
        pct = row.get("pct_chg", np.nan)
        pe26 = row.get("pe_2026e", np.nan)
        pe_dyn = row.get("pe_dynamic", np.nan)
        peg = row.get("peg_2026e", np.nan)
        score = row.get("strength_score", 0)
        if pd.notna(pct) and pct >= 8:
            return "短线过热"
        if pd.notna(peg) and peg < 0.8 and score >= 60:
            return "强势且估值可接受"
        if pd.notna(pe26) and pe26 > 80:
            return "估值偏贵"
        if pd.notna(pe_dyn) and pe_dyn < 20 and score >= 55:
            return "低估修复"
        if score >= 75:
            return "板块强势"
        if pd.notna(pct) and pct < -3:
            return "走弱观察"
        return "正常跟踪"

    df["valuation_signal"] = df.apply(signal, axis=1)
    return df


def format_table(df):
    cols = [
        "code", "name", "sector", "focus_level", "price", "pct_chg", "ytd_pct",
        "turnover_billion", "market_cap_billion", "pe_dynamic", "pe_2026e", "pe_2027e",
        "profit_growth_27_vs_26", "peg_2026e", "strength_score", "valuation_signal", "notes"
    ]
    show = df[[c for c in cols if c in df.columns]].copy()
    cn = {
        "code": "代码", "name": "公司", "sector": "板块", "focus_level": "级别",
        "price": "股价", "pct_chg": "涨跌幅%", "ytd_pct": "YTD%",
        "turnover_billion": "成交额(亿)", "market_cap_billion": "市值(亿)",
        "pe_dynamic": "动态PE", "pe_2026e": "26E PE", "pe_2027e": "27E PE",
        "profit_growth_27_vs_26": "27/26利润增速%", "peg_2026e": "PEG",
        "strength_score": "强度分", "valuation_signal": "信号", "notes": "备注"
    }
    show = show.rename(columns=cn)
    return show


st.title("AI产业链估值自动刷新监测表")

with st.sidebar:
    st.header("设置")
    refresh = st.selectbox("自动刷新频率", [0, 15, 30, 60, 120], index=2, format_func=lambda x: "不自动刷新" if x == 0 else f"{x} 秒")
    sector_filter = st.multiselect("板块筛选", [])
    focus_filter = st.multiselect("级别筛选", ["核心", "持仓", "观察"], default=[])
    st.caption("预测净利/EPS 请在 stock_pool.csv 里维护。")

pool = load_pool()
try:
    quotes = load_realtime_quotes()
    df = pool.merge(quotes, on="code", how="left")
except Exception as e:
    st.warning(f"实时行情获取失败：{e}")
    df = pool.copy()
    for c in ["price", "pct_chg", "turnover_billion", "market_cap_billion", "pe_dynamic", "pb", "ytd_pct"]:
        df[c] = np.nan

# If quote name is available and local name empty, fill.
df["name"] = df["name"].fillna(df.get("rt_name"))
df = calculate_scores(df)

all_sectors = sorted(df["sector"].dropna().unique().tolist())
with st.sidebar:
    sector_filter = st.multiselect("选择板块", all_sectors, default=[])

view = df.copy()
if sector_filter:
    view = view[view["sector"].isin(sector_filter)]
if focus_filter:
    view = view[view["focus_level"].isin(focus_filter)]

last_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
st.caption(f"数据刷新时间：{last_time} ｜ 股票池：{len(pool)} 条 ｜ 当前显示：{len(view)} 条")

# Sector cards
sector_summary = (
    df.groupby("sector", dropna=False)
    .agg(
        公司数=("code", "count"),
        平均涨跌幅=("pct_chg", "mean"),
        平均YTD=("ytd_pct", "mean"),
        成交额合计=("turnover_billion", "sum"),
        平均强度=("strength_score", "mean"),
    )
    .reset_index()
    .sort_values("平均强度", ascending=False)
)

st.subheader("板块强度")
card_cols = st.columns(min(5, max(1, len(sector_summary))))
for i, row in sector_summary.head(10).iterrows():
    with card_cols[i % len(card_cols)]:
        st.metric(
            label=f"{row['sector']}｜{int(row['公司数'])}家公司",
            value=f"强度 {row['平均强度']:.1f}",
            delta=f"均涨跌 {row['平均涨跌幅']:.2f}%",
        )

left, right = st.columns([2, 1])
with left:
    st.subheader("个股监测表")
    table = format_table(view.sort_values(["strength_score", "pct_chg"], ascending=False))
    st.dataframe(
        table,
        use_container_width=True,
        height=560,
        hide_index=True,
    )
with right:
    st.subheader("今日重点")
    top_sector = sector_summary.head(1)
    if len(top_sector):
        st.write(f"最强板块：**{top_sector.iloc[0]['sector']}**")
    top_stocks = view.sort_values("strength_score", ascending=False).head(5)
    st.write("强度前五：")
    for _, r in top_stocks.iterrows():
        st.write(f"{r['name']}：{r['pct_chg']:.2f}%｜强度 {r['strength_score']:.1f}｜{r['valuation_signal']}")

    hot = view[view["valuation_signal"].isin(["短线过热", "估值偏贵", "走弱观察"])].head(8)
    st.write("风险提示：")
    if len(hot):
        for _, r in hot.iterrows():
            st.write(f"{r['name']}：{r['valuation_signal']}")
    else:
        st.write("暂无明显风险信号")

st.subheader("板块强度图")
if len(sector_summary):
    fig = px.bar(sector_summary, x="sector", y="平均强度", hover_data=["平均涨跌幅", "成交额合计", "平均YTD"])
    st.plotly_chart(fig, use_container_width=True)

csv = format_table(view).to_csv(index=False).encode("utf-8-sig")
st.download_button("导出当前监测表 CSV", csv, file_name=f"ai_valuation_monitor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv", mime="text/csv")

if refresh > 0:
    time.sleep(refresh)
    st.rerun()
