"""
3D相机定位数据可视化客户端 — PyQt6 本地桌面版
解析日志文件，交互式图表 + 统计表格
"""

import sys
import re
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from datetime import datetime
from collections import defaultdict

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QTableWidget, QTableWidgetItem, QLabel, QFrame,
    QHeaderView, QSizePolicy, QScrollArea,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont

# ── 配置 ──
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3d相机定位日志")
X_CENTER, X_TOL = 850, 25
Y_CENTER, Y_TOL = 1700, 100
MODE_LABELS = {'A': 'A模式(极低)', 'B': 'B模式(偏低)', 'N': '正常', 'C': 'C模式(偏高)'}
MODE_COLORS_MAP = {'A': '#e74c3c', 'B': '#f39c12', 'N': '#2ecc71', 'C': '#3498db'}
KEYS = ['A', 'B', 'N', 'C']

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100

# ── 解析日志 ──
def parse_logs(log_dir):
    pattern = re.compile(
        r'PosCount:\d+\s+SendTime:(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+'
        r'X:([\d.-]+)\s+Y:([\d.-]+)\s+Z:([\d.-]+)\s+Q1:([\d.-]+)'
    )
    rows = []
    for fp in sorted(glob.glob(os.path.join(log_dir, "*.log"))):
        with open(fp, 'r', encoding='utf-8') as f:
            text = f.read()
        for m in pattern.finditer(text):
            try:
                ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                rows.append({
                    'time': ts, 'x': float(m.group(2)), 'y': float(m.group(3)),
                    'z': float(m.group(4)), 'q1': float(m.group(5)),
                })
            except ValueError:
                continue
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df['mode'] = np.where(df['x'] < 500, 'A',
                np.where(df['x'] < 825, 'B',
                np.where(df['x'] <= 875, 'N', 'C')))
    df['date'] = df['time'].dt.strftime('%m-%d')
    df['hour'] = df['time'].dt.hour
    df['x_normal'] = (df['x'] >= X_CENTER - X_TOL) & (df['x'] <= X_CENTER + X_TOL)
    df['y_normal'] = (df['y'] >= Y_CENTER - Y_TOL) & (df['y'] <= Y_CENTER + Y_TOL)
    return df

df = parse_logs(LOG_DIR)
if df.empty:
    print("未找到有效数据")
    sys.exit(1)
print(f"共解析 {len(df)} 条记录")

# ── 统计计算 ──
x_norm_rate = df['x_normal'].mean() * 100
y_norm_rate = df['y_normal'].mean() * 100
a_rate = (df['mode'] == 'A').mean() * 100

def compute_daily_stats():
    daily = df.groupby('date').agg(
        条数=('x', 'count'), X均值=('x', 'mean'), Y均值=('y', 'mean'),
        X正常数=('x_normal', 'sum'), Y正常数=('y_normal', 'sum'),
    ).reset_index()
    daily['X偏离'] = daily['X均值'] - X_CENTER
    daily['Y偏离'] = daily['Y均值'] - Y_CENTER
    daily['X正常率'] = (daily['X正常数'] / daily['条数'] * 100).round(1)
    daily['Y正常率'] = (daily['Y正常数'] / daily['条数'] * 100).round(1)
    daily['XY均正常率'] = (100 - (100 - daily['X正常率']) - (100 - daily['Y正常率'])).clip(lower=0).round(1)
    daily['异常率'] = (100 - daily['XY均正常率']).round(1)
    for c in ['X均值', 'Y均值', 'X偏离', 'Y偏离']:
        daily[c] = daily[c].round(1)
    return daily

def compute_mode_stats():
    rows = []
    for k in KEYS:
        mask = df['mode'] == k
        sub = df[mask]
        rows.append({
            '模式': MODE_LABELS[k], '数量': len(sub),
            '占比': f"{len(sub)/len(df)*100:.1f}%",
            'X均值': f"{sub['x'].mean():.1f}" if len(sub) else '-',
            'X标准差': f"{sub['x'].std():.1f}" if len(sub) else '-',
            '范围': f"{sub['x'].min():.0f}~{sub['x'].max():.0f}" if len(sub) else '-',
        })
    return pd.DataFrame(rows)

def compute_hourly_stats():
    hourly = df.groupby('hour').agg(
        总数=('x', 'count'), A模式数=('mode', lambda s: (s == 'A').sum()), X均值=('x', 'mean'),
    ).reset_index()
    hourly['A模式占比'] = (hourly['A模式数'] / hourly['总数'] * 100).round(1)
    hourly['X偏离'] = (hourly['X均值'] - X_CENTER).round(1)
    hourly['X均值'] = hourly['X均值'].round(1)
    hourly.rename(columns={'hour': '小时'}, inplace=True)
    return hourly

def compute_transition_matrix():
    seq = df['mode'].values
    trans = defaultdict(int)
    for i in range(1, len(seq)):
        trans[(seq[i-1], seq[i])] += 1
    mat = np.zeros((4, 4), dtype=int)
    for (f, t), cnt in trans.items():
        mat[KEYS.index(f)][KEYS.index(t)] = cnt
    result = pd.DataFrame(mat, columns=[MODE_LABELS[k] for k in KEYS],
                           index=[MODE_LABELS[k] for k in KEYS])
    result.index.name = '从\\至'
    return result.reset_index()

daily_stats = compute_daily_stats()
mode_stats = compute_mode_stats()
hourly_stats = compute_hourly_stats()
transition_df = compute_transition_matrix()

# ── 通用组件 ──
class StatCard(QFrame):
    def __init__(self, title, value, color):
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(f"""
            QFrame {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 12px; }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        lbl_title = QLabel(title)
        lbl_title.setStyleSheet("color: #7f8c8d; font-size: 13px;")
        lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_value = QLabel(value)
        lbl_value.setStyleSheet(f"color: {color}; font-size: 26px; font-weight: bold;")
        lbl_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_title)
        layout.addWidget(lbl_value)

class DataFrameTable(QTableWidget):
    def __init__(self, data_df, min_rows=0):
        super().__init__()
        self.setup_from_df(data_df, min_rows)

    def setup_from_df(self, data_df, min_rows=0):
        rows, cols = max(len(data_df), min_rows), len(data_df.columns)
        self.setRowCount(rows)
        self.setColumnCount(cols)
        self.setHorizontalHeaderLabels(list(data_df.columns))
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.setAlternatingRowColors(True)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.verticalHeader().setVisible(False)
        self.setStyleSheet("""
            QTableWidget { gridline-color: #ddd; font-size: 13px; }
            QTableWidget::item { padding: 4px; }
            QHeaderView::section { background: #2c3e50; color: white; font-weight: bold;
                                    padding: 6px; border: none; font-size: 13px; }
        """)
        for r in range(len(data_df)):
            for c, col in enumerate(data_df.columns):
                val = data_df.iloc[r, c]
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if r % 2 == 1:
                    item.setBackground(QColor('#ecf0f1'))
                self.setItem(r, c, item)

class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=10, height=5):
        self.fig = Figure(figsize=(width, height), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

# ── Tab 1: 数据总览 ──
class OverviewTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)

        cards = QHBoxLayout()
        cards.addWidget(StatCard('总记录数', str(len(df)), '#2c3e50'))
        cards.addWidget(StatCard('X正常率', f'{x_norm_rate:.1f}%', '#2ecc71' if x_norm_rate > 70 else '#e74c3c'))
        cards.addWidget(StatCard('Y正常率', f'{y_norm_rate:.1f}%', '#2ecc71' if y_norm_rate > 95 else '#e74c3c'))
        cards.addWidget(StatCard('A模式占比', f'{a_rate:.1f}%', '#e74c3c'))
        layout.addLayout(cards)

        layout.addWidget(QLabel('全局统计'))
        global_data = pd.DataFrame([
            {'指标': '最小值', 'X轴': f"{df['x'].min():.2f}", 'Y轴': f"{df['y'].min():.2f}"},
            {'指标': '最大值', 'X轴': f"{df['x'].max():.2f}", 'Y轴': f"{df['y'].max():.2f}"},
            {'指标': '均值',   'X轴': f"{df['x'].mean():.2f}", 'Y轴': f"{df['y'].mean():.2f}"},
            {'指标': '标准差', 'X轴': f"{df['x'].std():.2f}", 'Y轴': f"{df['y'].std():.2f}"},
            {'指标': '正常率', 'X轴': f"{x_norm_rate:.1f}%", 'Y轴': f"{y_norm_rate:.1f}%"},
            {'指标': '均值偏移', 'X轴': f"{df['x'].mean()-X_CENTER:.1f}", 'Y轴': f"{df['y'].mean()-Y_CENTER:.1f}"},
        ])
        layout.addWidget(DataFrameTable(global_data))

        layout.addWidget(QLabel('每日统计'))
        layout.addWidget(DataFrameTable(daily_stats))
        layout.addStretch()

# ── Tab 2: 分布分析 ──
class DistributionTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)

        canvas1 = MplCanvas(self, width=14, height=5)
        ax1, ax2 = canvas1.fig.subplots(1, 2)
        ax1.hist(df['x'], bins=60, color='#4C72B0', edgecolor='white', alpha=0.85)
        ax1.axvline(X_CENTER, color='red', ls='--', lw=1.5, label=f'中心值 {X_CENTER}')
        ax1.axvspan(X_CENTER-X_TOL, X_CENTER+X_TOL, alpha=0.15, color='green', label=f'正常范围 {X_CENTER}±{X_TOL}')
        ax1.set_title('X轴分布直方图', fontweight='bold')
        ax1.set_xlabel('X坐标'); ax1.set_ylabel('频次'); ax1.legend(fontsize=9)

        ax2.hist(df['y'], bins=60, color='#55A868', edgecolor='white', alpha=0.85)
        ax2.axvline(Y_CENTER, color='red', ls='--', lw=1.5, label=f'中心值 {Y_CENTER}')
        ax2.axvspan(Y_CENTER-Y_TOL, Y_CENTER+Y_TOL, alpha=0.15, color='green', label=f'正常范围 {Y_CENTER}±{Y_TOL}')
        ax2.set_title('Y轴分布直方图', fontweight='bold')
        ax2.set_xlabel('Y坐标'); ax2.set_ylabel('频次'); ax2.legend(fontsize=9)

        canvas1.fig.suptitle('3D相机定位 — X/Y轴分布对比', fontsize=14, fontweight='bold')
        canvas1.draw()
        layout.addWidget(canvas1)

        layout.addWidget(QLabel('X轴模式分类'))
        layout.addWidget(DataFrameTable(mode_stats))

        canvas2 = MplCanvas(self, width=10, height=6)
        ax = canvas2.fig.add_subplot(111)
        for k in KEYS:
            mask = df['mode'] == k
            ax.scatter(df.loc[mask, 'x'], df.loc[mask, 'q1'], c=MODE_COLORS_MAP[k],
                       s=12, alpha=0.6, label=MODE_LABELS[k])
        ax.axvline(X_CENTER, color='gray', ls=':', lw=1)
        ax.axhline(0, color='gray', ls=':', lw=1)
        ax.set_title('Q1四元数 vs X坐标散点图', fontweight='bold')
        ax.set_xlabel('X坐标'); ax.set_ylabel('Q1'); ax.legend()
        canvas2.draw()
        layout.addWidget(canvas2)
        layout.addStretch()

# ── Tab 3: 时间序列 ──
class TimeSeriesTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)

        canvas1 = MplCanvas(self, width=14, height=5)
        ax1 = canvas1.fig.add_subplot(111)
        ts = df['time'].values
        for k in KEYS:
            mask = df['mode'] == k
            ax1.scatter(df.loc[mask, 'time'], df.loc[mask, 'x'], c=MODE_COLORS_MAP[k],
                        s=10, alpha=0.7, label=f"{MODE_LABELS[k]} ({mask.sum()}条)")
        ax1.axhline(X_CENTER, color='red', ls='--', lw=1)
        ax1.axhspan(X_CENTER-X_TOL, X_CENTER+X_TOL, alpha=0.1, color='green')
        ax1.set_title('X轴时间序列（按模式着色）', fontweight='bold')
        ax1.set_xlabel('时间'); ax1.set_ylabel('X坐标'); ax1.legend(fontsize=9, loc='lower right')
        canvas1.fig.autofmt_xdate()
        canvas1.draw()
        layout.addWidget(canvas1)

        canvas2 = MplCanvas(self, width=14, height=4)
        ax2 = canvas2.fig.add_subplot(111)
        yn = df['y_normal']
        ax2.scatter(df.loc[yn, 'time'], df.loc[yn, 'y'], c='#2ecc71', s=10, alpha=0.7,
                    label=f"正常 ({yn.sum()}条)")
        ax2.scatter(df.loc[~yn, 'time'], df.loc[~yn, 'y'], c='#e74c3c', s=18, alpha=0.9,
                    label=f"越界 ({(~yn).sum()}条)")
        ax2.axhline(Y_CENTER, color='red', ls='--', lw=1)
        ax2.axhspan(Y_CENTER-Y_TOL, Y_CENTER+Y_TOL, alpha=0.1, color='green')
        ax2.set_title('Y轴时间序列', fontweight='bold')
        ax2.set_xlabel('时间'); ax2.set_ylabel('Y坐标'); ax2.legend(fontsize=9)
        canvas2.fig.autofmt_xdate()
        canvas2.draw()
        layout.addWidget(canvas2)

        layout.addWidget(QLabel('按小时统计'))
        layout.addWidget(DataFrameTable(hourly_stats))
        layout.addStretch()

# ── Tab 4: 趋势分析 ──
class TrendTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)

        # 每日箱线图
        canvas1 = MplCanvas(self, width=14, height=6)
        ax1, ax2 = canvas1.fig.subplots(1, 2)
        days = sorted(df['date'].unique())
        x_by_day = [df.loc[df['date']==d, 'x'].values for d in days]
        y_by_day = [df.loc[df['date']==d, 'y'].values for d in days]
        bp1 = ax1.boxplot(x_by_day, tick_labels=days, patch_artist=True, showmeans=True,
                          meanprops=dict(marker='D', markerfacecolor='red', markersize=5))
        for p in bp1['boxes']: p.set_facecolor('#4C72B0'); p.set_alpha(0.6)
        ax1.axhspan(X_CENTER-X_TOL, X_CENTER+X_TOL, alpha=0.1, color='green')
        ax1.axhline(X_CENTER, color='red', ls='--', lw=1)
        ax1.set_title('X轴每日箱线图', fontweight='bold'); ax1.set_ylabel('X坐标')
        for i, d in enumerate(days):
            rate = ((x_by_day[i] >= X_CENTER-X_TOL) & (x_by_day[i] <= X_CENTER+X_TOL)).mean() * 100
            ax1.text(i+1, ax1.get_ylim()[1]*0.95, f'{rate:.0f}%', ha='center', fontsize=8,
                     color='green' if rate > 70 else 'red', fontweight='bold')

        bp2 = ax2.boxplot(y_by_day, tick_labels=days, patch_artist=True, showmeans=True,
                          meanprops=dict(marker='D', markerfacecolor='red', markersize=5))
        for p in bp2['boxes']: p.set_facecolor('#55A868'); p.set_alpha(0.6)
        ax2.axhspan(Y_CENTER-Y_TOL, Y_CENTER+Y_TOL, alpha=0.1, color='green')
        ax2.axhline(Y_CENTER, color='red', ls='--', lw=1)
        ax2.set_title('Y轴每日箱线图', fontweight='bold'); ax2.set_ylabel('Y坐标')
        for i, d in enumerate(days):
            rate = ((y_by_day[i] >= Y_CENTER-Y_TOL) & (y_by_day[i] <= Y_CENTER+Y_TOL)).mean() * 100
            ax2.text(i+1, ax2.get_ylim()[1]*0.98, f'{rate:.0f}%', ha='center', fontsize=8,
                     color='green' if rate > 95 else 'red', fontweight='bold')

        canvas1.fig.suptitle('每日分布箱线图（绿色区=正常范围，红色菱形=均值，顶部=正常率）',
                             fontsize=12, fontweight='bold', y=1.01)
        canvas1.draw()
        layout.addWidget(canvas1)

        # 按小时A模式占比
        canvas2 = MplCanvas(self, width=10, height=5)
        ax = canvas2.fig.add_subplot(111)
        h = hourly_stats['小时'].astype(str)
        ax.bar(h, hourly_stats['总数'], color='#bdc3c7', alpha=0.7, label='总条数')
        ax.set_ylabel('总条数', color='#bdc3c7')
        ax2t = ax.twinx()
        ax2t.plot(h, hourly_stats['A模式占比'], 'ro-', lw=2, markersize=8, label='A模式占比')
        ax2t.set_ylabel('A模式占比 (%)', color='red')
        ax2t.set_ylim(0, 70)
        for hi, rate in zip(h, hourly_stats['A模式占比']):
            if rate > 30:
                ax2t.annotate(f'{rate:.0f}%', xy=(hi, rate), fontsize=9, fontweight='bold',
                              color='darkred', ha='center', va='bottom')
        ax.set_title('按小时统计 — A模式触发占比', fontweight='bold')
        ax.set_xlabel('小时')
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2t.get_legend_handles_labels()
        ax.legend(lines1+lines2, labels1+labels2, loc='upper left')
        canvas2.draw()
        layout.addWidget(canvas2)

        # 状态转换矩阵
        canvas3 = MplCanvas(self, width=7, height=6)
        ax3 = canvas3.fig.add_subplot(111)
        mat_data = transition_df.iloc[:, 1:].values
        labels = [MODE_LABELS[k] for k in KEYS]
        im = ax3.imshow(mat_data, cmap='YlOrRd')
        ax3.set_xticks(range(4)); ax3.set_yticks(range(4))
        ax3.set_xticklabels(labels); ax3.set_yticklabels(labels)
        ax3.set_xlabel('转换至'); ax3.set_ylabel('从')
        for i in range(4):
            for j in range(4):
                ax3.text(j, i, f'{int(mat_data[i,j])}', ha='center', va='center',
                         fontsize=13, fontweight='bold',
                         color='white' if mat_data[i,j] > mat_data.max()*0.5 else 'black')
        ax3.set_title('X轴状态转换矩阵\n（行=当前状态，列=下一状态，数值=转换次数）',
                      fontsize=12, fontweight='bold')
        canvas3.fig.colorbar(im, ax=ax3, label='转换次数')
        canvas3.draw()
        layout.addWidget(canvas3)

        layout.addWidget(QLabel('状态转换次数表'))
        layout.addWidget(DataFrameTable(transition_df))
        layout.addStretch()

# ── Tab 5: 综合仪表盘 ──
class DashboardTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        canvas = MplCanvas(self, width=18, height=14)

        # 3x3 子图
        axes = canvas.fig.subplots(3, 3)

        # 1: X分布
        ax = axes[0, 0]
        ax.hist(df['x'], bins=60, color='#4C72B0', edgecolor='white', alpha=0.85)
        ax.axvspan(X_CENTER-X_TOL, X_CENTER+X_TOL, alpha=0.15, color='green')
        ax.set_title('X轴分布', fontweight='bold')

        # 2: Y分布
        ax = axes[0, 1]
        ax.hist(df['y'], bins=60, color='#55A868', edgecolor='white', alpha=0.85)
        ax.axvspan(Y_CENTER-Y_TOL, Y_CENTER+Y_TOL, alpha=0.15, color='green')
        ax.set_title('Y轴分布', fontweight='bold')

        # 3: 模式占比饼图
        ax = axes[0, 2]
        mode_counts = [(df['mode']==k).sum() for k in KEYS]
        pie_colors = [MODE_COLORS_MAP[k] for k in KEYS]
        pie_labels = [f"{MODE_LABELS[k]}\n{c}条({c/len(df)*100:.1f}%)" for k, c in zip(KEYS, mode_counts)]
        ax.pie(mode_counts, labels=pie_labels, colors=pie_colors, startangle=90,
               textprops={'fontsize': 8})
        ax.set_title('X轴模式占比', fontweight='bold')

        # 4: X时间序列
        ax = axes[1, 0]
        for k in KEYS:
            mask = df['mode'] == k
            ax.scatter(df.loc[mask, 'time'], df.loc[mask, 'x'], c=MODE_COLORS_MAP[k],
                       s=4, alpha=0.5)
        ax.axhspan(X_CENTER-X_TOL, X_CENTER+X_TOL, alpha=0.1, color='green')
        ax.set_title('X轴时间序列', fontweight='bold'); ax.set_ylabel('X')
        canvas.fig.autofmt_xdate()

        # 5: Y时间序列
        ax = axes[1, 1]
        ax.scatter(df['time'], df['y'], c='#55A868', s=4, alpha=0.5)
        ax.axhspan(Y_CENTER-Y_TOL, Y_CENTER+Y_TOL, alpha=0.1, color='green')
        ax.set_title('Y轴时间序列', fontweight='bold'); ax.set_ylabel('Y')

        # 6: Q1 vs X
        ax = axes[1, 2]
        for k in KEYS:
            mask = df['mode'] == k
            ax.scatter(df.loc[mask, 'x'], df.loc[mask, 'q1'], c=MODE_COLORS_MAP[k],
                       s=6, alpha=0.4, label=MODE_LABELS[k])
        ax.axhline(0, color='gray', ls=':', lw=0.5)
        ax.set_title('Q1 vs X', fontweight='bold'); ax.legend(fontsize=7, markerscale=0.5)

        # 7: 每日X均值
        ax = axes[2, 0]
        days = daily_stats['date']
        ax.bar(days, daily_stats['X均值'], color='#4C72B0', alpha=0.7)
        ax.axhline(X_CENTER, color='red', ls='--')
        ax.set_title('每日X均值', fontweight='bold'); ax.set_ylabel('X均值')
        for i, v in enumerate(daily_stats['X均值']):
            ax.text(i, v+5, f'{v:.0f}', ha='center', fontsize=7)

        # 8: 每日正常率
        ax = axes[2, 1]
        x_pos = np.arange(len(days))
        ax.bar(x_pos-0.2, daily_stats['X正常率'], 0.35, color='#4C72B0', label='X正常率')
        ax.bar(x_pos+0.2, daily_stats['Y正常率'], 0.35, color='#55A868', label='Y正常率')
        ax.set_xticks(x_pos); ax.set_xticklabels(days)
        ax.set_ylim(0, 110); ax.axhline(80, color='orange', ls='--', lw=0.8, label='80%线')
        ax.set_title('每日正常率', fontweight='bold'); ax.set_ylabel('正常率(%)')
        ax.legend(fontsize=7)

        # 9: 转换矩阵
        ax = axes[2, 2]
        mat = transition_df.iloc[:, 1:].values
        im = ax.imshow(mat, cmap='YlOrRd')
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(KEYS); ax.set_yticklabels(KEYS)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{int(mat[i,j])}', ha='center', va='center',
                        fontsize=9, fontweight='bold')
        ax.set_title('状态转换矩阵', fontweight='bold')

        canvas.fig.suptitle('3D相机定位数据综合仪表盘', fontsize=16, fontweight='bold', y=1.01)
        canvas.draw()
        layout.addWidget(canvas)
        layout.addStretch()

# ── 主窗口 ──
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('3D相机定位数据分析客户端')
        self.setMinimumSize(1200, 800)
        self.setStyleSheet("QMainWindow { background: #f5f6fa; }")

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 顶部标题栏
        header = QFrame()
        header.setStyleSheet("background: #2c3e50; color: white; padding: 12px;")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(10, 8, 10, 8)
        title = QLabel('3D相机定位数据分析客户端')
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setFont(QFont('SimHei', 16, QFont.Weight.Bold))
        title.setStyleSheet("color: white;")
        header_layout.addWidget(title)

        subtitle = QLabel(
            f'数据范围: {df["time"].min().strftime("%Y-%m-%d")} ~ '
            f'{df["time"].max().strftime("%Y-%m-%d")}  |  '
            f'总记录: {len(df)}条  |  X正常: {X_CENTER}±{X_TOL}  |  Y正常: {Y_CENTER}±{Y_TOL}'
        )
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("color: #ecf0f1; font-size: 13px; background: #34495e; padding: 6px;")
        header_layout.addWidget(subtitle)
        main_layout.addWidget(header)

        # Tab页签
        tabs = QTabWidget()
        tabs.setStyleSheet("""
            QTabWidget::pane { border: 1px solid #ddd; }
            QTabBar::tab { background: #ecf0f1; padding: 10px 24px; font-size: 14px;
                           border: 1px solid #ddd; border-bottom: none; margin-right: 2px; }
            QTabBar::tab:selected { background: white; font-weight: bold; }
        """)

        scroll_overview = QScrollArea()
        scroll_overview.setWidgetResizable(True)
        scroll_overview.setWidget(OverviewTab())

        scroll_dist = QScrollArea()
        scroll_dist.setWidgetResizable(True)
        scroll_dist.setWidget(DistributionTab())

        scroll_ts = QScrollArea()
        scroll_ts.setWidgetResizable(True)
        scroll_ts.setWidget(TimeSeriesTab())

        scroll_trend = QScrollArea()
        scroll_trend.setWidgetResizable(True)
        scroll_trend.setWidget(TrendTab())

        scroll_dash = QScrollArea()
        scroll_dash.setWidgetResizable(True)
        scroll_dash.setWidget(DashboardTab())

        tabs.addTab(scroll_overview, '数据总览')
        tabs.addTab(scroll_dist, '分布分析')
        tabs.addTab(scroll_ts, '时间序列')
        tabs.addTab(scroll_trend, '趋势分析')
        tabs.addTab(scroll_dash, '综合仪表盘')
        main_layout.addWidget(tabs)

# ── 启动 ──
if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setFont(QFont('SimHei', 10))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
