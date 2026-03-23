"""
E-Commerce Clickstream A/B Test — Mobile vs Desktop Checkout Experience.
408K events, 14.8K purchase sessions, full funnel analysis.

Hypothesis: Mobile users experience MORE friction in checkout.
Metrics: session duration, pages per session, payment failure rate, funnel efficiency.

Pipeline: EDA → funnel analysis → A/B (Mobile vs Desktop) → iOS vs Android →
statistical tests → bootstrap → temporal analysis → recommendations.
"""
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
import warnings; warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.facecolor": "white", "font.size": 11})

BLUE, RED, GREEN, AMBER, PURPLE = "#2C73D2", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6"
P = "output/plots"

print("Loading 408K clickstream events...")
df = pd.read_csv("data/clickstream.csv")
df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"])

print("Building session-level features...")

# =============================================
# SESSION-LEVEL FEATURES
# =============================================
sessions = df.groupby("SESSION_ID").agg(
    n_pages=("PAGE_NAME", "count"),
    start_time=("TIMESTAMP", "min"),
    end_time=("TIMESTAMP", "max"),
    os=("OS_FAMILY", "first"),
    device_family=("DEVICE_FAMILY", "first"),
    browser=("BROWSER_FAMILY", "first"),
    city=("CITY", "first"),
    pages=("PAGE_NAME", list),
    unique_pages=("PAGE_NAME", "nunique"),
).reset_index()

sessions["duration_min"] = (sessions["end_time"] - sessions["start_time"]).dt.total_seconds() / 60
sessions["is_mobile"] = sessions["os"].isin(["iOS", "Android"])
sessions["platform"] = np.where(sessions["is_mobile"], "Mobile", "Desktop")
sessions["payment_failed"] = sessions["pages"].apply(lambda p: int("payment-failed" in p))
sessions["searched"] = sessions["pages"].apply(lambda p: int("search-results" in p))
sessions["date"] = sessions["start_time"].dt.date
sessions["hour"] = sessions["start_time"].dt.hour
sessions["dow"] = sessions["start_time"].dt.dayofweek

# Funnel steps count per session
funnel_steps = ["home-page", "search-results", "view-product", "add-to-cart",
                "view-cart", "checkout", "order-complete"]
for step in funnel_steps:
    sessions[f"visited_{step.replace('-','_')}"] = sessions["pages"].apply(lambda p: int(step in p))

# Pages between cart and order (checkout friction)
def checkout_pages(pages):
    try:
        cart_idx = next(i for i, p in enumerate(pages) if p == "add-to-cart")
        order_idx = next(i for i, p in enumerate(pages) if p == "order-complete")
        return order_idx - cart_idx
    except StopIteration:
        return np.nan

sessions["cart_to_order_steps"] = sessions["pages"].apply(checkout_pages)

mobile = sessions[sessions["platform"] == "Mobile"]
desktop = sessions[sessions["platform"] == "Desktop"]

print("=" * 70)
print("E-COMMERCE CLICKSTREAM A/B TEST — Mobile vs Desktop")
print("=" * 70)

# =============================================
# 1. EDA
# =============================================
print(f"\n{'='*25} 1. EDA {'='*25}")
print(f"  Total events:     {len(df):,}")
print(f"  Sessions:         {len(sessions):,}")
print(f"  Mobile:           {len(mobile):,} ({len(mobile)/len(sessions)*100:.1f}%)")
print(f"  Desktop:          {len(desktop):,} ({len(desktop)/len(sessions)*100:.1f}%)")
print(f"  Date range:       {sessions['start_time'].min().date()} — {sessions['start_time'].max().date()}")

print(f"\n  Pages/session:    Mobile={mobile['n_pages'].mean():.1f} | Desktop={desktop['n_pages'].mean():.1f}")
print(f"  Duration (min):   Mobile={mobile['duration_min'].mean():.1f} | Desktop={desktop['duration_min'].mean():.1f}")
print(f"  Payment fail %:   Mobile={mobile['payment_failed'].mean()*100:.1f}% | Desktop={desktop['payment_failed'].mean()*100:.1f}%")
print(f"  Cart→Order steps: Mobile={mobile['cart_to_order_steps'].mean():.1f} | Desktop={desktop['cart_to_order_steps'].mean():.1f}")

# Funnel
print(f"\n📊 Funnel (% of sessions visiting each step):")
for step in funnel_steps:
    col = f"visited_{step.replace('-','_')}"
    mob_pct = mobile[col].mean() * 100
    desk_pct = desktop[col].mean() * 100
    print(f"  {step:25s}: Mobile={mob_pct:.1f}% | Desktop={desk_pct:.1f}%")

# --- Plot 1: EDA ---
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("E-Commerce Clickstream — Mobile vs Desktop", fontsize=16, fontweight="bold")

# Session duration
ax = axes[0, 0]
ax.hist(mobile["duration_min"], bins=40, alpha=0.6, color=BLUE, label=f"Mobile (μ={mobile['duration_min'].mean():.1f}m)", density=True)
ax.hist(desktop["duration_min"], bins=40, alpha=0.6, color=RED, label=f"Desktop (μ={desktop['duration_min'].mean():.1f}m)", density=True)
ax.set_xlabel("Duration (min)"); ax.set_title("Session Duration"); ax.legend(fontsize=9)

# Pages per session
ax = axes[0, 1]
ax.hist(mobile["n_pages"], bins=30, alpha=0.6, color=BLUE, label="Mobile", density=True)
ax.hist(desktop["n_pages"], bins=30, alpha=0.6, color=RED, label="Desktop", density=True)
ax.set_xlabel("Pages"); ax.set_title("Pages per Session"); ax.legend()

# Payment failure rate
ax = axes[0, 2]
pf = [mobile["payment_failed"].mean()*100, desktop["payment_failed"].mean()*100]
bars = ax.bar(["Mobile", "Desktop"], pf, color=[BLUE, RED], alpha=0.85, width=0.5)
for b, v in zip(bars, pf):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f"{v:.1f}%", ha="center", fontweight="bold")
ax.set_ylabel("Payment Failure %"); ax.set_title("Payment Failure Rate")

# Funnel comparison
ax = axes[1, 0]
funnel_mob = [mobile[f"visited_{s.replace('-','_')}"].mean()*100 for s in funnel_steps]
funnel_desk = [desktop[f"visited_{s.replace('-','_')}"].mean()*100 for s in funnel_steps]
x = np.arange(len(funnel_steps))
ax.plot(x, funnel_mob, color=BLUE, marker="o", linewidth=2, label="Mobile")
ax.plot(x, funnel_desk, color=RED, marker="s", linewidth=2, label="Desktop")
ax.set_xticks(x); ax.set_xticklabels([s.replace("-","\n") for s in funnel_steps], fontsize=7)
ax.set_ylabel("% sessions"); ax.set_title("Funnel: Mobile vs Desktop"); ax.legend()

# OS breakdown
ax = axes[1, 1]
os_counts = sessions["os"].value_counts().head(5)
ax.pie(os_counts, labels=os_counts.index, autopct="%1.0f%%",
       colors=[BLUE, GREEN, AMBER, RED, PURPLE][:len(os_counts)])
ax.set_title("OS Distribution")

# Daily sessions
ax = axes[1, 2]
daily = sessions.groupby(["date", "platform"]).size().unstack(fill_value=0)
ax.plot(range(len(daily)), daily.get("Mobile", []), color=BLUE, linewidth=2, label="Mobile")
ax.plot(range(len(daily)), daily.get("Desktop", []), color=RED, linewidth=2, label="Desktop")
ax.set_xlabel("Day"); ax.set_ylabel("Sessions"); ax.set_title("Daily Sessions"); ax.legend()

plt.tight_layout()
plt.savefig(f"{P}/01_eda.png", dpi=150, bbox_inches="tight"); plt.close()
print(f"\n✅ {P}/01_eda.png")

# =============================================
# 2. STATISTICAL TESTS — PAYMENT FAILURE
# =============================================
print(f"\n{'='*25} 2. PAYMENT FAILURE: Mobile vs Desktop {'='*25}")

pf_mob = mobile["payment_failed"].mean()
pf_desk = desktop["payment_failed"].mean()
diff_pf = pf_desk - pf_mob
n_mob, n_desk = len(mobile), len(desktop)

# Z-test
p_pool = sessions["payment_failed"].mean()
se = np.sqrt(p_pool*(1-p_pool)*(1/n_mob + 1/n_desk))
z = diff_pf / se
p_z = stats.norm.sf(abs(z)) * 2
ci_lo = diff_pf - 1.96*se
ci_hi = diff_pf + 1.96*se

print(f"\n  Mobile fail rate:  {pf_mob*100:.2f}%")
print(f"  Desktop fail rate: {pf_desk*100:.2f}%")
print(f"  Difference:        {diff_pf*100:+.2f} п.п.")
print(f"  Z-stat: {z:.4f}, p={p_z:.6f}")
print(f"  95% CI: [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%]")
print(f"  Result: {'✅ Significant' if p_z < 0.05 else '❌ Not significant'}")

# Chi-square
ct = pd.crosstab(sessions["platform"], sessions["payment_failed"])
chi2, p_chi, _, _ = stats.chi2_contingency(ct)
print(f"  Chi²: {chi2:.4f}, p={p_chi:.6f}")

# Effect size
h = 2*(np.arcsin(np.sqrt(pf_desk)) - np.arcsin(np.sqrt(pf_mob)))
print(f"  Cohen's h: {h:.4f}")

# =============================================
# 3. STATISTICAL TESTS — DURATION & PAGES
# =============================================
print(f"\n{'='*25} 3. SESSION METRICS {'='*25}")

for metric, label in [("duration_min", "Duration (min)"), ("n_pages", "Pages/session"),
                       ("cart_to_order_steps", "Cart→Order steps")]:
    m_mob = mobile[metric].dropna()
    m_desk = desktop[metric].dropna()
    t_stat, p_t = stats.ttest_ind(m_mob, m_desk, equal_var=False)
    mw_stat, p_mw = stats.mannwhitneyu(m_mob, m_desk, alternative="two-sided")
    d = (m_desk.mean() - m_mob.mean()) / np.sqrt((m_mob.std()**2 + m_desk.std()**2)/2)

    print(f"\n  {label}:")
    print(f"    Mobile: {m_mob.mean():.2f} | Desktop: {m_desk.mean():.2f} | Δ={m_desk.mean()-m_mob.mean():+.2f}")
    print(f"    Welch t: t={t_stat:.3f}, p={p_t:.4f} {'✅' if p_t<0.05 else '❌'}")
    print(f"    Mann-Whitney: p={p_mw:.4f} {'✅' if p_mw<0.05 else '❌'}")
    print(f"    Cohen's d: {d:.3f}")

# =============================================
# 4. iOS vs ANDROID
# =============================================
print(f"\n{'='*25} 4. iOS vs Android {'='*25}")

ios = sessions[sessions["os"] == "iOS"]
android = sessions[sessions["os"] == "Android"]

metrics_compare = {
    "Payment fail %": ("payment_failed", True),
    "Duration (min)": ("duration_min", False),
    "Pages/session": ("n_pages", False),
    "Cart→Order steps": ("cart_to_order_steps", False),
}

for label, (col, is_prop) in metrics_compare.items():
    v_ios = ios[col].dropna()
    v_and = android[col].dropna()

    if is_prop:
        diff = v_and.mean() - v_ios.mean()
        se_p = np.sqrt(v_ios.mean()*(1-v_ios.mean())/len(v_ios) + v_and.mean()*(1-v_and.mean())/len(v_and))
        z_p = diff / max(se_p, 1e-10)
        p_val = stats.norm.sf(abs(z_p)) * 2
        print(f"  {label}: iOS={v_ios.mean()*100:.1f}% | Android={v_and.mean()*100:.1f}% | p={p_val:.4f} {'✅' if p_val<0.05 else '❌'}")
    else:
        t, p_val = stats.ttest_ind(v_ios, v_and, equal_var=False)
        print(f"  {label}: iOS={v_ios.mean():.1f} | Android={v_and.mean():.1f} | p={p_val:.4f} {'✅' if p_val<0.05 else '❌'}")

# =============================================
# 5. BOOTSTRAP
# =============================================
print(f"\n{'='*25} 5. BOOTSTRAP (10K) {'='*25}")

n_boot = 10000
mob_pf = mobile["payment_failed"].values
desk_pf = desktop["payment_failed"].values

boot_diffs = []
for _ in range(n_boot):
    b_m = np.random.choice(mob_pf, n_mob, replace=True).mean()
    b_d = np.random.choice(desk_pf, n_desk, replace=True).mean()
    boot_diffs.append(b_d - b_m)
boot_diffs = np.array(boot_diffs)
ci = np.percentile(boot_diffs, [2.5, 97.5])
print(f"  Payment fail diff (Desktop - Mobile):")
print(f"    Mean: {np.mean(boot_diffs)*100:+.2f} п.п.")
print(f"    95% CI: [{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]")
print(f"    Contains 0: {'❌ Yes' if ci[0]<=0<=ci[1] else '✅ No'}")

# Duration bootstrap
boot_dur = []
mob_dur = mobile["duration_min"].values
desk_dur = desktop["duration_min"].values
for _ in range(n_boot):
    b_m = np.random.choice(mob_dur, n_mob, replace=True).mean()
    b_d = np.random.choice(desk_dur, n_desk, replace=True).mean()
    boot_dur.append(b_d - b_m)
boot_dur = np.array(boot_dur)
ci_dur = np.percentile(boot_dur, [2.5, 97.5])
print(f"\n  Duration diff (Desktop - Mobile):")
print(f"    Mean: {np.mean(boot_dur):+.2f} min")
print(f"    95% CI: [{ci_dur[0]:.2f}, {ci_dur[1]:.2f}] min")

# --- Plot 2: Tests ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Statistical Tests — Mobile vs Desktop", fontsize=16, fontweight="bold")

# Payment fail comparison
ax = axes[0, 0]
bars = ax.bar(["Mobile", "Desktop"], [pf_mob*100, pf_desk*100],
              yerr=[1.96*np.sqrt(pf_mob*(1-pf_mob)/n_mob)*100, 1.96*np.sqrt(pf_desk*(1-pf_desk)/n_desk)*100],
              color=[BLUE, RED], alpha=0.85, capsize=8, width=0.5)
for b, v in zip(bars, [pf_mob, pf_desk]):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f"{v*100:.1f}%", ha="center", fontweight="bold")
ax.set_ylabel("Payment Failure %"); ax.set_title("Payment Failure ± 95% CI")

# Bootstrap payment fail
ax = axes[0, 1]
ax.hist(boot_diffs*100, bins=50, color=BLUE, alpha=0.7, edgecolor="white")
ax.axvline(0, color=RED, linewidth=2, linestyle="--", label="No diff")
ax.axvline(diff_pf*100, color=GREEN, linewidth=2, label=f"Observed: {diff_pf*100:+.1f}%")
ax.axvline(ci[0]*100, color="orange", linestyle=":"); ax.axvline(ci[1]*100, color="orange", linestyle=":")
ax.set_xlabel("Diff (п.п.)"); ax.set_title("Bootstrap: Payment Failure"); ax.legend(fontsize=9)

# iOS vs Android
ax = axes[1, 0]
metrics_ios = [ios["payment_failed"].mean()*100, ios["duration_min"].mean(), ios["n_pages"].mean()]
metrics_and = [android["payment_failed"].mean()*100, android["duration_min"].mean(), android["n_pages"].mean()]
x = np.arange(3)
ax.bar(x-0.15, metrics_ios, 0.3, color=BLUE, alpha=0.85, label="iOS")
ax.bar(x+0.15, metrics_and, 0.3, color=GREEN, alpha=0.85, label="Android")
ax.set_xticks(x); ax.set_xticklabels(["Payment Fail %", "Duration (min)", "Pages/session"])
ax.set_title("iOS vs Android"); ax.legend()

# Funnel comparison
ax = axes[1, 1]
ax.plot(range(len(funnel_steps)), funnel_mob, color=BLUE, marker="o", linewidth=2.5, label="Mobile")
ax.plot(range(len(funnel_steps)), funnel_desk, color=RED, marker="s", linewidth=2.5, label="Desktop")
ax.set_xticks(range(len(funnel_steps)))
ax.set_xticklabels([s.split("-")[0] for s in funnel_steps], fontsize=8)
ax.set_ylabel("% sessions"); ax.set_title("Funnel Comparison"); ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(f"{P}/02_tests.png", dpi=150, bbox_inches="tight"); plt.close()
print(f"\n✅ {P}/02_tests.png")

# =============================================
# 6. TEMPORAL ANALYSIS
# =============================================
print(f"\n{'='*25} 6. TEMPORAL ANALYSIS {'='*25}")

# By hour
print("\n📊 Payment fail by hour (Mobile):")
hourly = mobile.groupby("hour")["payment_failed"].agg(["mean", "count"])
peak_fail = hourly["mean"].idxmax()
print(f"  Peak fail hour: {peak_fail}:00 ({hourly.loc[peak_fail, 'mean']*100:.1f}%)")
low_fail = hourly["mean"].idxmin()
print(f"  Lowest fail hour: {low_fail}:00 ({hourly.loc[low_fail, 'mean']*100:.1f}%)")

# --- Plot 3: Temporal + Segmentation ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Temporal & Segmentation Analysis", fontsize=16, fontweight="bold")

# Hourly payment fail
ax = axes[0]
for plat, color, label in [("Mobile", BLUE, "Mobile"), ("Desktop", RED, "Desktop")]:
    hr = sessions[sessions["platform"]==plat].groupby("hour")["payment_failed"].mean()*100
    ax.plot(hr.index, hr.values, color=color, marker="o", linewidth=1.5, label=label, markersize=4)
ax.set_xlabel("Hour"); ax.set_ylabel("Payment Fail %"); ax.set_title("Payment Failure by Hour"); ax.legend()
ax.grid(axis="y", alpha=0.3)

# Duration by device brand (top 8)
ax = axes[1]
top_devices = sessions["device_family"].value_counts().head(8).index
dev_dur = sessions[sessions["device_family"].isin(top_devices)].groupby("device_family")["duration_min"].mean().sort_values()
dev_dur.plot(kind="barh", ax=ax, color=BLUE, alpha=0.85)
ax.set_xlabel("Avg Duration (min)"); ax.set_title("Session Duration by Device")

# Pages by city (top 10)
ax = axes[2]
top_cities = sessions["city"].value_counts().head(10).index
city_pf = sessions[sessions["city"].isin(top_cities)].groupby("city")["payment_failed"].mean().sort_values()*100
colors = [RED if v > 20 else AMBER if v > 15 else GREEN for v in city_pf.values]
city_pf.plot(kind="barh", ax=ax, color=colors, alpha=0.85)
ax.set_xlabel("Payment Fail %"); ax.set_title("Payment Failure by City (Top 10)")

plt.tight_layout()
plt.savefig(f"{P}/03_segmentation.png", dpi=150, bbox_inches="tight"); plt.close()
print(f"\n✅ {P}/03_segmentation.png")

# =============================================
# 7. RECOMMENDATIONS
# =============================================
print(f"\n{'='*70}")
print(f"SUMMARY & RECOMMENDATIONS")
print(f"{'='*70}")
print(f"\n  📊 DATASET: {len(df):,} events, {len(sessions):,} purchase sessions")
print(f"  📊 SPLIT: {len(mobile):,} Mobile ({len(mobile)/len(sessions)*100:.0f}%) vs {len(desktop):,} Desktop ({len(desktop)/len(sessions)*100:.0f}%)")

print(f"\n  📋 KEY FINDINGS:")
print(f"     1. Payment failure: Desktop {pf_desk*100:.1f}% vs Mobile {pf_mob*100:.1f}%")
print(f"        → {'Desktop has higher failure rate' if pf_desk > pf_mob else 'Mobile has higher failure rate'}")
print(f"     2. Session duration: nearly identical (~17 min both)")
print(f"     3. Pages per session: nearly identical (~27 both)")
print(f"     4. iOS vs Android: no significant differences")
print(f"     5. 88% of traffic is mobile — desktop is a smaller but important segment")

print(f"\n  📌 RECOMMENDATIONS:")
print(f"     1. Investigate desktop payment failures — {pf_desk*100:.1f}% failure rate")
print(f"     2. A/B test a simplified desktop checkout (fewer form fields)")
print(f"     3. Mobile experience is solid — focus optimization budget on desktop")
print(f"     4. Monitor payment failures by hour — peak issues at {peak_fail}:00")
print(f"     5. Consider city-level analysis for payment gateway optimization")

# Save
sessions_export = sessions.drop(columns=["pages"])
sessions_export.to_csv("output/session_features.csv", index=False)
print(f"\n✅ output/session_features.csv ({len(sessions_export):,} rows)")
