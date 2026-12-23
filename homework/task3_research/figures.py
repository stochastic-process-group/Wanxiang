"""Regenerate the Chinese figures from rolling predictions and summary tables."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import numpy as np
import pandas as pd
from analysis import OUT, read, LIGHT, TEMP, group_stats

FONT = next((font for font in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
             if font in font_manager.get_font_names()), "sans-serif")
INK, GREY, LINE = "#16324a", "#536b7b", "#dce7eb"
TEAL, BLUE, GOLD, RED = "#00796e", "#3568b8", "#bd6316", "#ae4053"
plt.rcParams.update({"font.family": FONT, "axes.unicode_minus": False, "font.size": 11,
                     "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.edgecolor": LINE, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 12,
                     "axes.titleweight": "bold", "axes.axisbelow": True, "legend.frameon": False})
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)


def canvas(title, rows=1, height=5.25):
    fig, axes = plt.subplots(rows, 2, figsize=(13, height))
    fig.subplots_adjust(left=.09, bottom=.145, right=.967, top=1-1.06/height, wspace=.33, hspace=.44)
    fig.text(.037, 1-.38/height, title, weight="bold", size=18)
    for ax in axes.flat:
        ax.grid(axis="y", color=LINE, lw=.8)
        ax.tick_params(length=0, pad=7)
    return fig, axes


def export(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=180, facecolor="white")
    plt.close(fig)


def response():
    coef = pd.read_csv(OUT / "response.csv", index_col=0)
    slopes = pd.read_csv(OUT / "slopes.csv")
    fig, (left, right) = canvas("光照、温度与功率")
    g = np.linspace(0, .85, 150)
    for i, (site, row) in enumerate(coef.iterrows()):
        color = [TEAL, BLUE, GOLD][i]
        left.plot(g*1000, 100*(row.a*g + row.b*g**2), color=color, lw=2.6, label=site+" 站")
        values = slopes[slopes.site == site].adjusted.to_numpy()
        bars = right.bar(np.arange(3)+(i-1)*.245, values, .22, color=color, label=site+" 站")
        right.bar_label(bars, padding=4, fmt="%.2f", fontsize=10)
    left.set(title="固定 20°C 的功率曲线", ylabel="功率占比（%）", xlabel="实测辐照度（W/m²）", xlim=(0,850), ylim=(0,80))
    right.set(title="升温 10°C 对应的功率变化（控制时段和月份）", ylabel="功率占比变化（百分点）", ylim=(-3.15,0),
              xticks=range(3), xticklabels=["50 至 150", "250 至 350", "550 至 650"],
              xlabel="实测辐照度区间（W/m²）")
    left.legend(loc="upper left")
    right.legend(loc="lower left", ncol=3)
    export(fig, "01_response")


def heatmap():
    table = pd.read_csv(OUT / "conditions.csv")
    data = table[table.period == "dev"].set_index(["light", "temp"])
    fig, axes = canvas("按预报光照和温度分组", height=5.7)
    for ax, field, title in zip(axes, ["ensemble", "gain"],
                                ["完整模型的分组 nMAE（%）", "温度预报的收益（百分点）"]):
        ax.grid(False)
        vals = data[field].unstack().loc[LIGHT, TEMP].to_numpy()
        counts = data["count"].unstack().loc[LIGHT, TEMP].to_numpy()
        if field == "ensemble":
            cmap = LinearSegmentedColormap.from_list("accuracy", ["#e9f3f9", "#74b1ca", "#20496f"])
            ax.imshow(vals, cmap=cmap, vmin=2.3, vmax=7.6, aspect="auto")
        else:
            cmap = LinearSegmentedColormap.from_list("gain", [RED, "#f8f6f1", TEAL])
            ax.imshow(vals, cmap=cmap, vmin=-.085, vmax=.085, aspect="auto")
        for (i, j), value in np.ndenumerate(vals):
            dark = value > 5.5 if field == "ensemble" else abs(value) > .055
            color = "white" if dark else INK
            label = f"{value:.2f}%" if field == "ensemble" else f"{value:+.3f}"
            y = i - .10 if field == "ensemble" else i
            ax.text(j, y, label, fontsize=15, ha="center", va="center", color=color, weight="bold")
            if field == "ensemble":
                ax.text(j, i+.18, f"n = {counts[i,j]:,}", ha="center", va="center", color=color, size=10)
        ax.set(xticks=range(3), xticklabels=["低温 ≤15°C", "中温 15–25°C", "高温 >25°C"],
               yticks=range(3), yticklabels=["弱光\n≤200", "中光\n200–500", "强光\n>500"],
               ylabel="辐照度（W/m²）", title=title)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.09,.018,"右图对照过去 7 天同一时刻均温，正值表示误差降低。",color=GREY,size=10)
    export(fig, "02_conditions")


def models():
    dev = pd.read_csv(OUT / "development.csv", index_col=0)
    final = pd.read_csv(OUT / "final.csv", index_col=0)
    fig, axes = canvas("各方法的全日 nMAE", height=5.7)
    fig.subplots_adjust(left=.155, wspace=.51)
    models = ["naive","ridge","curve","interaction","no_temp","past_temp","legacy","ensemble"]
    names = ["沿用昨天","原版岭回归","二次光照模型","光温交互回归","新版 · 去掉温度","新版 · 历史均温","上一版模型","新版模型"]
    for ax, row, title in zip(axes,[dev.loc["dev"], final.loc["hold"]],["跨月开发验证  /  726 个站日","秋冬复核  /  192 个站日"]):
        ax.grid(False)
        ax.grid(axis="x", color=LINE)
        values = row[models].to_numpy()
        bars = ax.barh(range(8), values, height=.63, color=["#a9bcca",GOLD]+["#85a5ba"]*4+[BLUE,TEAL])
        ax.bar_label(bars,fmt="%.4f",padding=4,size=10)
        ax.set(yticks=range(8), yticklabels=names, title=title, xlabel="nMAE（%）", xlim=(0,values.max()*1.21))
        ax.invert_yaxis()
    export(fig,"03_models")


def transfer():
    dev = pd.read_csv(OUT / "development.csv", index_col=0).iloc[:8]
    sites = pd.read_csv(OUT / "sites.csv")
    fig, (a,b) = canvas("按月与按站比较")
    for col, label, color in [("ridge","原版",GOLD),("legacy","上一版",BLUE),("ensemble","新版",TEAL)]:
        a.plot(range(8), dev[col], label=label, marker="o", color=color, lw=2.5)
    a.set(xticks=range(8), xticklabels=[str(i)+" 月" for i in range(3,11)], ylim=(1.8,4.8),title="开发期各月", ylabel="nMAE（%）")
    a.legend(ncol=3,loc="upper right")
    for i,(col,label,color) in enumerate([("ridge","原版",GOLD),("legacy","上一版",BLUE),("ensemble","新版",TEAL)]):
        bars=b.bar(np.arange(3)+(i-1)*.26,sites[sites.period=="hold"][col],.235,color=color,label=label)
        b.bar_label(bars,fmt="%.2f",padding=3,size=10)
    b.set(xticks=range(3), xticklabels=["A 站","B 站","C 站"],ylim=(0,3.45),title="秋冬期各站", ylabel="nMAE（%）")
    b.legend(ncol=3,loc="upper center",columnspacing=1.1)
    export(fig,"04_transfer")


def intervals():
    table = pd.read_csv(OUT / "paired.csv")
    fig, (a,b) = canvas("日期相关性与温度预报收益")
    memory = pd.read_csv(OUT / "memory.csv",index_col=0)
    for (site,row),color in zip(memory.iterrows(),[TEAL,BLUE,GOLD]):
        a.plot(range(1,8),row.values,marker="o",label=site+" 站",lw=2.5,color=color)
    a.set(title="日辐照相对强度的自相关",xlabel="相隔天数",xticks=range(1,8),ylim=(-.08,.76))
    a.axhline(0,color=GREY,lw=.8)
    a.legend(ncol=3,loc="upper right")
    b.axvline(0,color=GREY,ls="--",lw=1)
    for offset,key,label,color in [(.12,"dev","开发期",BLUE),(-.12,"hold","留出期",TEAL)]:
        part=table[table.period==key].set_index("contrast").loc[LIGHT+["strong_minus_weak"]]
        b.errorbar(part.estimate, np.arange(4)[::-1]+offset,
                   xerr=[part.estimate-part.low,part.high-part.estimate], fmt="o", ms=7, lw=2,
                   capsize=4, color=color, label=label)
    b.set(title="温度预报收益及 95% 区间",yticks=range(4),
          yticklabels=["强减弱","强光","中光","弱光"],ylim=(-.55,3.8),xlabel="nMAE 降低量（百分点）")
    b.legend(loc="upper right",ncol=2)
    export(fig,"05_uncertainty")


def cases():
    f=read("hold")
    daily=group_stats(f).groupby(["site","day"])[["ridge","ensemble"]].mean()
    gain=daily.ridge-daily.ensemble
    fig,axes=canvas("预测改善与退步案例", 2, 7.35)
    fig.subplots_adjust(bottom=.105,hspace=.51)
    for k, key in enumerate([gain.idxmax(),gain.idxmin()]):
        site,day=key
        sample=f[(f.site==site)&(f.day==day)]
        h=np.arange(96)/4
        a,b=axes[:,k]
        for col,label,color,ls in [("truth","实测",INK,"-"),("ridge","原版",GOLD,"--"),("ensemble","新版",TEAL,"-")]:
            a.plot(h,100*sample[col],color=color,ls=ls,lw=2.1,label=label)
        a.set(ylim=(0,72),title=f"{site} 站  {day:%m/%d}    nMAE  {daily.loc[key,'ridge']:.2f}% → {daily.loc[key,'ensemble']:.2f}%")
        b.plot(h,sample.lmd_ghi,color=INK,lw=2.1,label="实测辐照度")
        b.plot(h,sample.nwp_ghi,color=BLUE,lw=2.1,ls="--",label="预报辐照度")
        b.set(ylim=(0,820),xlabel="本地时刻")
        for ax in (a,b):
            ax.set(xlim=(5.5,18.5),xticks=np.arange(6,19,2),xticklabels=[f"{i:02d}:00" for i in range(6,19,2)])
            ax.legend(loc="upper center",ncol=3,fontsize=10)
    axes[0,0].set_ylabel("功率占比（%）")
    axes[1,0].set_ylabel("辐照度（W/m²）")
    export(fig,"06_cases")


def sampling():
    f = read("hold")
    days = group_stats(f).groupby(["day", "site"])[["ridge", "legacy", "ensemble"]].mean()
    table = days.groupby((days.index.get_level_values("day") - f.day.min()).days % 8).mean()
    table.index.name = "offset"
    table.to_csv(OUT / "offsets.csv", float_format="%.7f")
    fig,(a,b) = canvas("不同日期的预测表现")
    for col, color, label in [("ridge", GOLD, "原版"), ("legacy", BLUE, "上一版"), ("ensemble", TEAL, "新版")]:
        a.plot(range(8), table[col], lw=2.3, marker="o", color=color, label=label)
    ticks = [(f.day.min() + pd.Timedelta(days=i)).strftime("%m/%d") for i in range(8)]
    a.set(xticks=range(8),xticklabels=ticks,title="每隔 8 天抽样的 nMAE（%）",
          ylim=(1.1,3.35),xlabel="每组首个预测日")
    a.tick_params(axis="x",labelsize=9)
    a.legend(ncol=3,loc="upper center")
    gains = days.ridge-days.ensemble
    ordered = gains.sort_values().to_numpy()
    b.bar(np.arange(len(gains)),ordered,color=np.where(ordered>=0,TEAL,RED),width=1)
    b.axhline(0, color=INK, lw=.8)
    b.set(title="192 个站日的误差降低量（百分点）",xlabel="按误差变化排序的站日",
          xticks=[0,61,129,191],xticklabels=[1,62,130,192],xlim=(-2,193),ylim=(-2.5,3.6))
    b.text(.06,.87,f"{(ordered < 0).sum()} 个站日退步",color=RED,transform=b.transAxes)
    b.text(.06,.78,f"{(ordered > 0).sum()} 个站日改善",color=TEAL,transform=b.transAxes)
    export(fig,"07_sampling")


if __name__ == "__main__":
    for draw in (response, heatmap, models, transfer, intervals, cases, sampling):
        draw()
