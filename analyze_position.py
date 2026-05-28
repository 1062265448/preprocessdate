"""
3D相机定位数据可视化分析脚本
解析日志文件，生成X/Y轴统计图表
"""

import re
import os
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from datetime import datetime
from collections import defaultdict

# ── 配置 ──
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3d相机定位日志")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

X_CENTER, X_TOL = 850, 25    # X正常范围 825~875
Y_CENTER, Y_TOL = 1700, 100  # Y正常范围 1600~1800

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

# ── 解析日志 ──
def parse_logs(log_dir):
    records = []
    for fp in sorted(glob.glob(os.path.join(log_dir, "*.log"))):
        with open(fp, 'r', encoding='utf-8') as f:
            text = f.read()
        # 匹配每条记录
        pattern = re.compile(
            r'PosCount:\d+\s+SendTime:(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+'
            r'X:([\d.-]+)\s+Y:([\d.-]+)\s+Z:([\d.-]+)\s+Q1:([\d.-]+)'
        )
        for m in pattern.finditer(text):
            try:
                ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                x, y, z, q1 = float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
                records.append({'time': ts, 'x': x, 'y': y, 'z': z, 'q1': q1})
            except ValueError:
                continue
    return records

records = parse_logs(LOG_DIR)
if not records:
    print("未找到有效数据"); exit(1)

print(f"共解析 {len(records)} 条记录")

xs = np.array([r['x'] for r in records])
ys = np.array([r['y'] for r in records])
q1s = np.array([r['q1'] for r in records])
ts = [r['time'] for r in records]

# 分类: A模式(X<500), B模式(500<X<825), 正常(825<=X<=875), C模式(X>875)
mode = np.where(xs < 500, 'A', np.where(xs < 825, 'B', np.where(xs <= 875, 'N', 'C')))

# ── 图1: X/Y轴分布直方图对比 ──
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
ax.hist(xs, bins=60, color='#4C72B0', edgecolor='white', alpha=0.85)
ax.axvline(X_CENTER, color='red', ls='--', lw=1.5, label=f'中心值 {X_CENTER}')
ax.axvspan(X_CENTER - X_TOL, X_CENTER + X_TOL, alpha=0.15, color='green', label=f'正常范围 {X_CENTER}±{X_TOL}')
ax.set_title('X轴分布直方图', fontsize=14, fontweight='bold')
ax.set_xlabel('X坐标')
ax.set_ylabel('频次')
ax.legend(fontsize=9)
ax.annotate(f'A模式\nX≈{xs[xs<500].mean():.0f}', xy=(390, ax.get_ylim()[1]*0.6),
            fontsize=11, color='darkred', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='darkred'), xytext=(500, ax.get_ylim()[1]*0.75))

ax = axes[1]
ax.hist(ys, bins=60, color='#55A868', edgecolor='white', alpha=0.85)
ax.axvline(Y_CENTER, color='red', ls='--', lw=1.5, label=f'中心值 {Y_CENTER}')
ax.axvspan(Y_CENTER - Y_TOL, Y_CENTER + Y_TOL, alpha=0.15, color='green', label=f'正常范围 {Y_CENTER}±{Y_TOL}')
ax.set_title('Y轴分布直方图', fontsize=14, fontweight='bold')
ax.set_xlabel('Y坐标')
ax.set_ylabel('频次')
ax.legend(fontsize=9)

fig.suptitle('3D相机定位 — X/Y轴分布对比', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'chart1_xy_distribution.png'), bbox_inches='tight')
plt.close()
print("图1 已生成: chart1_xy_distribution.png")

# ── 图2: X轴时间序列 + 模式着色 ──
fig, ax = plt.subplots(figsize=(18, 6))
colors_map = {'A': '#e74c3c', 'B': '#f39c12', 'N': '#2ecc71', 'C': '#3498db'}
for m_val, color in colors_map.items():
    mask = mode == m_val
    ax.scatter(np.array(ts)[mask], xs[mask], c=color, s=10, alpha=0.7,
               label=f'{"A模式(极低)" if m_val=="A" else "B模式(偏低)" if m_val=="B" else "正常" if m_val=="N" else "C模式(偏高)"} ({mask.sum()}条)')
ax.axhline(X_CENTER, color='red', ls='--', lw=1)
ax.axhspan(X_CENTER - X_TOL, X_CENTER + X_TOL, alpha=0.1, color='green')
ax.set_title('X轴时间序列（按模式着色）', fontsize=14, fontweight='bold')
ax.set_xlabel('时间')
ax.set_ylabel('X坐标')
ax.legend(fontsize=9, loc='lower right')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'chart2_x_timeseries.png'), bbox_inches='tight')
plt.close()
print("图2 已生成: chart2_x_timeseries.png")

# ── 图3: Y轴时间序列 ──
fig, ax = plt.subplots(figsize=(18, 4))
y_normal = (ys >= Y_CENTER - Y_TOL) & (ys <= Y_CENTER + Y_TOL)
ax.scatter(np.array(ts)[y_normal], ys[y_normal], c='#2ecc71', s=10, alpha=0.7, label=f'正常 ({y_normal.sum()}条)')
ax.scatter(np.array(ts)[~y_normal], ys[~y_normal], c='#e74c3c', s=18, alpha=0.9, label=f'越界 ({(~y_normal).sum()}条)')
ax.axhline(Y_CENTER, color='red', ls='--', lw=1)
ax.axhspan(Y_CENTER - Y_TOL, Y_CENTER + Y_TOL, alpha=0.1, color='green')
ax.set_title('Y轴时间序列', fontsize=14, fontweight='bold')
ax.set_xlabel('时间')
ax.set_ylabel('Y坐标')
ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'chart3_y_timeseries.png'), bbox_inches='tight')
plt.close()
print("图3 已生成: chart3_y_timeseries.png")

# ── 图4: 每日箱线图 ──
daily = defaultdict(list)
for r in records:
    daily[r['time'].strftime('%m-%d')].append(r)

days = sorted(daily.keys())
x_by_day = [np.array([r['x'] for r in daily[d]]) for d in days]
y_by_day = [np.array([r['y'] for r in daily[d]]) for d in days]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

bp = axes[0].boxplot(x_by_day, labels=days, patch_artist=True, showmeans=True,
                      meanprops=dict(marker='D', markerfacecolor='red', markersize=5))
for patch in bp['boxes']:
    patch.set_facecolor('#4C72B0'); patch.set_alpha(0.6)
axes[0].axhspan(X_CENTER - X_TOL, X_CENTER + X_TOL, alpha=0.1, color='green')
axes[0].axhline(X_CENTER, color='red', ls='--', lw=1)
axes[0].set_title('X轴每日箱线图', fontsize=14, fontweight='bold')
axes[0].set_ylabel('X坐标')
# 标注正常率
for i, d in enumerate(days):
    xd = x_by_day[i]
    rate = ((xd >= X_CENTER - X_TOL) & (xd <= X_CENTER + X_TOL)).mean() * 100
    axes[0].text(i + 1, axes[0].get_ylim()[1] * 0.95, f'{rate:.0f}%', ha='center', fontsize=8,
                 color='green' if rate > 70 else 'red', fontweight='bold')

bp = axes[1].boxplot(y_by_day, labels=days, patch_artist=True, showmeans=True,
                      meanprops=dict(marker='D', markerfacecolor='red', markersize=5))
for patch in bp['boxes']:
    patch.set_facecolor('#55A868'); patch.set_alpha(0.6)
axes[1].axhspan(Y_CENTER - Y_TOL, Y_CENTER + Y_TOL, alpha=0.1, color='green')
axes[1].axhline(Y_CENTER, color='red', ls='--', lw=1)
axes[1].set_title('Y轴每日箱线图', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Y坐标')
for i, d in enumerate(days):
    yd = y_by_day[i]
    rate = ((yd >= Y_CENTER - Y_TOL) & (yd <= Y_CENTER + Y_TOL)).mean() * 100
    axes[1].text(i + 1, axes[1].get_ylim()[1] * 0.98, f'{rate:.0f}%', ha='center', fontsize=8,
                 color='green' if rate > 95 else 'red', fontweight='bold')

fig.suptitle('每日分布箱线图（绿色区=正常范围，红色菱形=均值，顶部=正常率）', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'chart4_daily_boxplot.png'), bbox_inches='tight')
plt.close()
print("图4 已生成: chart4_daily_boxplot.png")

# ── 图5: Q1四元数 vs X散点图（关键区分特征）──
fig, ax = plt.subplots(figsize=(12, 8))
for m_val, color, lbl in [('A', '#e74c3c', 'A模式'), ('B', '#f39c12', 'B模式'),
                           ('N', '#2ecc71', '正常'), ('C', '#3498db', 'C模式')]:
    mask = mode == m_val
    ax.scatter(xs[mask], q1s[mask], c=color, s=12, alpha=0.6, label=lbl)
ax.axvline(X_CENTER, color='gray', ls=':', lw=1)
ax.axhline(0, color='gray', ls=':', lw=1)
ax.set_title('Q1四元数 vs X坐标散点图\n（Q1正负可区分正常态与A模式）', fontsize=14, fontweight='bold')
ax.set_xlabel('X坐标')
ax.set_ylabel('Q1')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'chart5_q1_vs_x.png'), bbox_inches='tight')
plt.close()
print("图5 已生成: chart5_q1_vs_x.png")

# ── 图6: 按小时统计A模式占比 ──
hourly = defaultdict(lambda: {'total': 0, 'a_mode': 0})
for r in records:
    h = r['time'].hour
    hourly[h]['total'] += 1
    if r['x'] < 500:
        hourly[h]['a_mode'] += 1

hours = sorted(hourly.keys())
totals = [hourly[h]['total'] for h in hours]
a_counts = [hourly[h]['a_mode'] for h in hours]
a_rates = [c / t * 100 if t > 0 else 0 for c, t in zip(a_counts, totals)]

fig, ax1 = plt.subplots(figsize=(12, 6))
bars = ax1.bar([str(h) for h in hours], totals, color='#bdc3c7', alpha=0.7, label='总条数')
ax1.set_ylabel('总条数', color='#bdc3c7')
ax1.set_xlabel('小时')

ax2 = ax1.twinx()
ax2.plot([str(h) for h in hours], a_rates, 'ro-', lw=2, markersize=8, label='A模式占比')
ax2.set_ylabel('A模式占比 (%)', color='red')
ax2.set_ylim(0, 70)

# 标注高占比时段
for h, rate in zip(hours, a_rates):
    if rate > 30:
        ax2.annotate(f'{rate:.0f}%', xy=(str(h), rate), fontsize=9, fontweight='bold',
                     color='darkred', ha='center', va='bottom')

ax1.set_title('按小时统计 — A模式触发占比', fontsize=14, fontweight='bold')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'chart6_hourly_a_mode.png'), bbox_inches='tight')
plt.close()
print("图6 已生成: chart6_hourly_a_mode.png")

# ── 图7: 状态转换桑基/频率矩阵 ──
mode_seq = list(mode)
transitions = defaultdict(int)
for i in range(1, len(mode_seq)):
    transitions[(mode_seq[i-1], mode_seq[i])] += 1

labels = ['A模式', 'B模式', '正常', 'C模式']
keys = ['A', 'B', 'N', 'C']
mat = np.zeros((4, 4))
for (f, t), cnt in transitions.items():
    mat[keys.index(f)][keys.index(t)] = cnt

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(mat, cmap='YlOrRd')
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(labels); ax.set_yticklabels(labels)
ax.set_xlabel('转换至'); ax.set_ylabel('从')
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{int(mat[i,j])}', ha='center', va='center',
                fontsize=13, fontweight='bold', color='white' if mat[i,j] > mat.max()*0.5 else 'black')
ax.set_title('X轴状态转换矩阵\n（行=当前状态，列=下一状态，数值=转换次数）', fontsize=13, fontweight='bold')
fig.colorbar(im, ax=ax, label='转换次数')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'chart7_transition_matrix.png'), bbox_inches='tight')
plt.close()
print("图7 已生成: chart7_transition_matrix.png")

# ── 图8: 综合仪表盘 ──
fig = plt.figure(figsize=(20, 14))

# 8a: X分布
ax1 = fig.add_subplot(3, 3, 1)
ax1.hist(xs, bins=60, color='#4C72B0', edgecolor='white', alpha=0.85)
ax1.axvspan(X_CENTER - X_TOL, X_CENTER + X_TOL, alpha=0.15, color='green')
ax1.set_title('X轴分布', fontweight='bold')

# 8b: Y分布
ax2 = fig.add_subplot(3, 3, 2)
ax2.hist(ys, bins=60, color='#55A868', edgecolor='white', alpha=0.85)
ax2.axvspan(Y_CENTER - Y_TOL, Y_CENTER + Y_TOL, alpha=0.15, color='green')
ax2.set_title('Y轴分布', fontweight='bold')

# 8c: 模式占比饼图
ax3 = fig.add_subplot(3, 3, 3)
mode_counts = [np.sum(mode == k) for k in keys]
mode_labels_pie = [f'{l}\n{c}条({c/len(mode)*100:.1f}%)' for l, c in zip(labels, mode_counts)]
colors_pie = ['#e74c3c', '#f39c12', '#2ecc71', '#3498db']
ax3.pie(mode_counts, labels=mode_labels_pie, colors=colors_pie, startangle=90, textprops={'fontsize': 9})
ax3.set_title('X轴模式占比', fontweight='bold')

# 8d: X时间序列
ax4 = fig.add_subplot(3, 3, 4)
for m_val, color in colors_map.items():
    mask = mode == m_val
    ax4.scatter(np.array(ts)[mask], xs[mask], c=color, s=4, alpha=0.5)
ax4.axhspan(X_CENTER - X_TOL, X_CENTER + X_TOL, alpha=0.1, color='green')
ax4.set_title('X轴时间序列', fontweight='bold')
ax4.set_ylabel('X')
ax4.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
fig.autofmt_xdate()

# 8e: Y时间序列
ax5 = fig.add_subplot(3, 3, 5)
ax5.scatter(ts, ys, c='#55A868', s=4, alpha=0.5)
ax5.axhspan(Y_CENTER - Y_TOL, Y_CENTER + Y_TOL, alpha=0.1, color='green')
ax5.set_title('Y轴时间序列', fontweight='bold')
ax5.set_ylabel('Y')
ax5.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

# 8f: Q1 vs X
ax6 = fig.add_subplot(3, 3, 6)
for m_val, color, lbl in [('A', '#e74c3c', 'A'), ('B', '#f39c12', 'B'),
                           ('N', '#2ecc71', 'N'), ('C', '#3498db', 'C')]:
    mask = mode == m_val
    ax6.scatter(xs[mask], q1s[mask], c=color, s=6, alpha=0.4, label=lbl)
ax6.axhline(0, color='gray', ls=':', lw=0.5)
ax6.set_title('Q1 vs X', fontweight='bold')
ax6.legend(fontsize=7, markerscale=0.5)

# 8g: 每日X均值
ax7 = fig.add_subplot(3, 3, 7)
daily_xmean = [xd.mean() for xd in x_by_day]
daily_ymean = [yd.mean() for yd in y_by_day]
ax7.bar(days, daily_xmean, color='#4C72B0', alpha=0.7)
ax7.axhline(X_CENTER, color='red', ls='--')
ax7.set_title('每日X均值', fontweight='bold')
ax7.set_ylabel('X均值')
for i, v in enumerate(daily_xmean):
    ax7.text(i, v + 5, f'{v:.0f}', ha='center', fontsize=7)

# 8h: 每日正常率
ax8 = fig.add_subplot(3, 3, 8)
x_rates = [((xd >= X_CENTER - X_TOL) & (xd <= X_CENTER + X_TOL)).mean() * 100 for xd in x_by_day]
y_rates = [((yd >= Y_CENTER - Y_TOL) & (yd <= Y_CENTER + Y_TOL)).mean() * 100 for yd in y_by_day]
x_pos = np.arange(len(days))
ax8.bar(x_pos - 0.2, x_rates, 0.35, color='#4C72B0', label='X正常率')
ax8.bar(x_pos + 0.2, y_rates, 0.35, color='#55A868', label='Y正常率')
ax8.set_xticks(x_pos); ax8.set_xticklabels(days)
ax8.set_ylim(0, 110)
ax8.axhline(80, color='orange', ls='--', lw=0.8, label='80%线')
ax8.set_title('每日正常率', fontweight='bold')
ax8.set_ylabel('正常率 (%)')
ax8.legend(fontsize=7)

# 8i: 状态转换矩阵
ax9 = fig.add_subplot(3, 3, 9)
im = ax9.imshow(mat, cmap='YlOrRd')
ax9.set_xticks(range(4)); ax9.set_yticks(range(4))
ax9.set_xticklabels(keys); ax9.set_yticklabels(keys)
for i in range(4):
    for j in range(4):
        ax9.text(j, i, f'{int(mat[i,j])}', ha='center', va='center', fontsize=9, fontweight='bold')
ax9.set_title('状态转换矩阵', fontweight='bold')

fig.suptitle('3D相机定位数据综合仪表盘', fontsize=18, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'chart8_dashboard.png'), bbox_inches='tight')
plt.close()
print("图8 已生成: chart8_dashboard.png")

print(f"\n全部图表已生成至: {OUTPUT_DIR}")
