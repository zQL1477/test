import os
import sys
import time
import csv
from datetime import datetime
from typing import Dict, Tuple, Optional

import numpy as np
import cv2

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QPixmap, QImage, QPainter, QFont, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFileDialog, QMessageBox, QSplitter, QGridLayout, QFrame, QTabWidget, QTextEdit,
    QProgressBar, QSlider, QCheckBox, QListWidget, QListWidgetItem, QComboBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QAction, QDialog,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsTextItem
)



import paddlex as pdx
you_paddlex = True


import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
you_tubiao = True

# 尽量兼容中文字体
if sys.platform.startswith('win'):
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
elif sys.platform == 'darwin':
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False


# ================= 图像读写（兼容中文路径） =================

def cv_duqu_anquan(lujing: str) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(lujing, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"读取图像失败: {e}")
        return None


def cv_baocun_anquan(lujing: str, img: np.ndarray) -> bool:
    try:
        ext = os.path.splitext(lujing)[1]
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(lujing)
        return True
    except Exception as e:
        print(f"保存图像失败: {e}")
        return False


# ================= 分割可视化（多类） =================

def diaose_ban(num_lei: int) -> Dict[int, Tuple[int, int, int]]:
    """稳定颜色（BGR），0=背景黑色"""
    ban = {0: (0, 0, 0)}
    rng = np.random.RandomState(2025)
    for cid in range(1, max(2, num_lei)):
        ban[cid] = tuple(int(x) for x in rng.randint(40, 230, size=3))
    return ban


def huizhi_biaoqian_tu(
    biaoqian_tu: np.ndarray,
    ban: Dict[int, Tuple[int, int, int]],
    keguan: Optional[Dict[int, bool]] = None,
) -> Tuple[np.ndarray, Dict[int, int]]:
    """返回：彩色mask(BGR) + 类别像素统计"""
    h, w = biaoqian_tu.shape[:2]
    mask = np.zeros((h, w, 3), dtype=np.uint8)

    unique, counts = np.unique(biaoqian_tu, return_counts=True)
    tongji = {int(c): int(n) for c, n in zip(unique.tolist(), counts.tolist())}

    for cid, color in ban.items():
        if cid == 0:
            continue
        if keguan is not None and cid in keguan and not keguan[cid]:
            continue
        mask[biaoqian_tu == cid] = color

    return mask, tongji


def quchu_label_map(yuce):
    """兼容 PaddleX 返回：dict 或 list[dict]"""
    if yuce is None:
        return None
    if isinstance(yuce, dict) and "label_map" in yuce:
        return yuce["label_map"]
    if isinstance(yuce, list) and yuce and isinstance(yuce[0], dict) and "label_map" in yuce[0]:
        return yuce[0]["label_map"]
    return None


def quchu_fenlei_list(yuce):
    """兼容分类返回：list[{'category','score'}] 或 dict"""
    if yuce is None:
        return []
    if isinstance(yuce, list):
        return yuce
    if isinstance(yuce, dict) and "category" in yuce and "score" in yuce:
        return [yuce]
    return []


# ================= 自定义图像视图（含空状态） =================

class KeSuofangTuShiTu(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QGraphicsView.NoFrame)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pix_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pix_item)

        self._tip_item = QGraphicsTextItem()
        self._tip_item.setDefaultTextColor(QColor("#B0B0B0"))
        self._tip_item.setFont(QFont("Microsoft YaHei", 12))
        self._tip_item.setZValue(10)
        self._scene.addItem(self._tip_item)

        self._you_tu = False

    def shezhi_tishi(self, text: str):
        self._you_tu = False
        self._pix_item.setPixmap(QPixmap())
        self._tip_item.setPlainText(text)
        self.resetTransform()
        sr = self.mapToScene(self.viewport().rect()).boundingRect()
        self._scene.setSceneRect(sr)
        QTimer.singleShot(0, self._zhongxin_tishi)

    def _zhongxin_tishi(self):
        br = self._tip_item.boundingRect()
        vr = self.mapToScene(self.viewport().rect()).boundingRect()
        c = vr.center()
        self._tip_item.setPos(c.x() - br.width() / 2, c.y() - br.height() / 2)

    def shezhi_tupian(self, bgr: Optional[np.ndarray]):
        if bgr is None:
            self.shezhi_tishi("暂无图像")
            return

        if bgr.ndim == 3:
            h, w, ch = bgr.shape
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        else:
            h, w = bgr.shape
            qimg = QImage(bgr.data, w, h, w, QImage.Format_Grayscale8).copy()

        pix = QPixmap.fromImage(qimg)
        self._pix_item.setPixmap(pix)
        self._scene.setSceneRect(0, 0, w, h)
        self.fitInView(self._pix_item, Qt.KeepAspectRatio)
        self._tip_item.setPlainText("")
        self._you_tu = True

    def wheelEvent(self, event):
        if not self._you_tu:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else (1 / 1.15)
        self.scale(factor, factor)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._you_tu:
            self.fitInView(self._pix_item, Qt.KeepAspectRatio)
        else:
            self._zhongxin_tishi()


# ================= 图表（可选） =================

class FenleiTongjiTu(FigureCanvas):
    def __init__(self, parent=None, width=4.5, height=3, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        fig.patch.set_facecolor((0, 0, 0, 0))
        self.ax = fig.add_subplot(111)
        super().__init__(fig)
        self.setParent(parent)
        self.setStyleSheet("background: transparent;")
        self.xianshi_kong("等待推理结果...")

    def xianshi_kong(self, text="暂无数据"):
        self.ax.clear()
        self.ax.axis('off')
        self.ax.text(0.5, 0.5, text, ha='center', va='center',
                     fontsize=12, color='#999999', fontweight='bold',
                     transform=self.ax.transAxes)
        self.draw()

    def tu_top1_vs_qita(self, top1_ming: str, top1_fen: float):
        self.ax.clear()
        top1_fen = float(max(0.0, min(1.0, top1_fen)))
        labels = [top1_ming, "其他"]
        sizes = [top1_fen, 1.0 - top1_fen]
        wedges, _, autotexts = self.ax.pie(
            sizes, labels=None, autopct='%1.1f%%', startangle=90, pctdistance=0.82,
            wedgeprops=dict(width=0.45, edgecolor='w')
        )
        for t in autotexts:
            t.set_fontsize(8)
            t.set_color('white')
            t.set_weight('bold')

        self.ax.legend(wedges, labels, title="Top-1 vs 其他",
                       loc="center left", bbox_to_anchor=(1, 0, 0.5, 1),
                       fontsize=9, frameon=False)
        self.ax.set_title("分类置信度（Top-1 vs 其他）", fontsize=11, pad=12, color='#444', fontweight='bold')
        self.figure.tight_layout()
        self.draw()


# ================= 分割图例（可隐藏类别 + 占比） =================

class FenGeTuLi(QWidget):
    kejian_gaibian = pyqtSignal(dict)  # {cid: bool}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ban: Dict[int, Tuple[int, int, int]] = {0: (0, 0, 0)}
        self.mingcheng: Dict[int, str] = {0: "背景"}
        self.kejian: Dict[int, bool] = {}

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)

        self.liebiao = QListWidget()
        v.addWidget(self.liebiao)

        tip = QLabel("提示：取消勾选可隐藏对应类别（影响叠加/抠图）")
        tip.setStyleSheet("color:#777;")
        v.addWidget(tip)

    def shezhi_meta(self, ban: Dict[int, Tuple[int, int, int]], mingcheng: Dict[int, str]):
        self.ban = ban or {0: (0, 0, 0)}
        self.mingcheng = mingcheng or {0: "背景"}

    def gengxin_tongji(self, tongji: Dict[int, int]):
        self.liebiao.clear()
        total = sum(tongji.values()) if tongji else 0
        if total <= 0:
            self.liebiao.addItem(QListWidgetItem("暂无分割结果"))
            return

        for cid in tongji.keys():
            if cid not in self.kejian:
                self.kejian[cid] = True

        cids = sorted(tongji.keys(), key=lambda c: tongji[c], reverse=True)

        for cid in cids:
            name = self.mingcheng.get(cid, f"class_{cid}")
            cnt = tongji[cid]
            pct = cnt / total * 100

            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(6, 2, 6, 2)

            cb = QCheckBox()
            cb.setChecked(self.kejian.get(cid, True))
            cb.stateChanged.connect(lambda state, c=cid: self._qiehuan(c, state))
            h.addWidget(cb)

            color = self.ban.get(cid, (200, 200, 200))
            sw = QLabel()
            sw.setFixedSize(14, 14)
            sw.setStyleSheet(f"background-color: rgb({color[2]},{color[1]},{color[0]}); border:1px solid #666;")
            h.addWidget(sw)

            lbl = QLabel(f"{name} | {pct:.1f}% ({cnt})")
            h.addWidget(lbl)
            h.addStretch()

            item = QListWidgetItem()
            item.setSizeHint(row.sizeHint())
            self.liebiao.addItem(item)
            self.liebiao.setItemWidget(item, row)

    def _qiehuan(self, cid: int, state: int):
        self.kejian[cid] = (state == Qt.Checked)
        self.kejian_gaibian.emit(dict(self.kejian))


# ================= 推理线程（线程内按需加载模型） =================

class TuiLiXianCheng(QThread):
    jindu = pyqtSignal(str, int)
    wancheng = pyqtSignal(dict)
    cuowu = pyqtSignal(str)

    def __init__(self, tupian_lujing: str, fenlei_moxing: Optional[str], fenge_moxing: Optional[str]):
        super().__init__()
        self.tupian_lujing = tupian_lujing
        self.fenlei_moxing = fenlei_moxing
        self.fenge_moxing = fenge_moxing

    def run(self):
        if not you_paddlex:
            self.cuowu.emit("未安装 PaddleX（paddlex），无法推理。")
            return
        if not self.tupian_lujing or not os.path.exists(self.tupian_lujing):
            self.cuowu.emit("图像路径无效。")
            return

        ops = (1 if self.fenlei_moxing else 0) + (1 if self.fenge_moxing else 0)
        if ops == 0:
            self.cuowu.emit("未选择任何模型。")
            return

        res = {"fenlei": None, "fenge": None}
        done = 0

        try:
            if self.fenlei_moxing:
                done += 1
                self.jindu.emit("正在加载并执行分类模型…", int(done / ops * 100))
                t0 = time.time()
                model = pdx.load_model(self.fenlei_moxing)
                pred = model.predict(self.tupian_lujing)
                res["fenlei"] = {"pred": pred, "time": time.time() - t0, "model_path": self.fenlei_moxing}

            if self.fenge_moxing:
                done += 1
                self.jindu.emit("正在加载并执行分割模型…", int(done / ops * 100))
                t0 = time.time()
                model = pdx.load_model(self.fenge_moxing)
                pred = model.predict(self.tupian_lujing)
                res["fenge"] = {"pred": pred, "time": time.time() - t0, "model_path": self.fenge_moxing}

            self.jindu.emit("推理完成", 100)
            self.wancheng.emit(res)
        except Exception as e:
            self.cuowu.emit(str(e))


# ================= 主窗口 =================

class YuleiShibieXitong(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("🐟 海洋鱼类图像分类与语义分割系统")
        self.setGeometry(100, 100, 1600, 900)

        # 清除锁：防止清除/换图时回调更新UI
        self.zhengzai_qingchu = False

        # 状态
        self.dangqian_tupian: Optional[str] = None
        self.yuantu: Optional[np.ndarray] = None
        self.dangqian_label_map: Optional[np.ndarray] = None

        # 分割显示
        self.ban = diaose_ban(20)
        self.mingcheng = {0: "背景"}
        self.kejian_lei: Dict[int, bool] = {}

        # 模型目录（只扫描目录名 -> 下拉框）
        self.fenlei_moxing: Dict[str, str] = {}
        self.fenge_moxing: Dict[str, str] = {}

        # 线程
        self.tuili_xiancheng: Optional[TuiLiXianCheng] = None

        self._chuangjian_ui()
        self._chuangjian_caidan()
        self._saomiao_moxing()

    # ---------- UI 小工具 ----------
    def _mianban(self, title: str, inner_layout):
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 10)
        outer.setSpacing(0)

        header = QLabel(title)
        header.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        header.setStyleSheet(
            "QLabel{padding:8px 10px;border:1px solid #AAA;border-bottom:none;"
            "border-top-left-radius:6px;border-top-right-radius:6px;}"
        )
        outer.addWidget(header)

        frame = QFrame()
        frame.setStyleSheet(
            "QFrame{border:1px solid #AAA;border-top:none;"
            "border-bottom-left-radius:6px;border-bottom-right-radius:6px;}"
        )
        frame.setLayout(inner_layout)
        inner_layout.setContentsMargins(10, 10, 10, 10)
        outer.addWidget(frame)
        return container

    def _chuangjian_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(15, 15, 15, 15)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(5)
        root.addWidget(splitter)

        # ===== 左侧：图像显示 =====
        left = QWidget()
        left_v = QVBoxLayout(left)

        grid = QGridLayout()
        grid.setSpacing(10)

        def mk_view(title, color_hex):
            w = QWidget()
            v = QVBoxLayout(w)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(0)
            lab = QLabel(title)
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet(f"background:{color_hex};color:white;font-weight:bold;padding:5px;")
            v.addWidget(lab)
            view = KeSuofangTuShiTu()
            view.setStyleSheet("background-color:#202020;")
            v.addWidget(view)
            return w, view

        self.w_yuantu, self.view_yuantu = mk_view("原始图像", "#1976D2")
        self.w_mask, self.view_mask = mk_view("分割掩码（多类着色）", "#7B1FA2")
        self.w_jieguo, self.view_jieguo = mk_view("叠加/抠图结果", "#388E3C")

        grid.addWidget(self.w_yuantu, 0, 0)
        grid.addWidget(self.w_mask, 0, 1)
        grid.addWidget(self.w_jieguo, 1, 0, 1, 2)

        left_v.addWidget(self._mianban("📷 图像分析视图（滚轮缩放/拖拽平移）", grid), stretch=3)

        # 控制条
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("叠加透明度:"))
        self.slider_touming = QSlider(Qt.Horizontal)
        self.slider_touming.setRange(0, 100)
        self.slider_touming.setValue(40)
        self.slider_touming.valueChanged.connect(self._touming_gaibian)
        ctrl.addWidget(self.slider_touming)
        self.lbl_touming = QLabel("40%")
        ctrl.addWidget(self.lbl_touming)

        ctrl.addSpacing(20)
        self.chk_koutu = QCheckBox("✂️ 抠图模式")
        self.chk_koutu.setToolTip("仅显示可见类别区域，背景置黑")
        self.chk_koutu.stateChanged.connect(self._koutu_qiehuan)
        ctrl.addWidget(self.chk_koutu)

        ctrl.addStretch()

        self.btn_dakai = QPushButton("📂 打开图像")
        self.btn_dakai.clicked.connect(self.dakai_tupian)
        self.btn_tuili = QPushButton("▶ 开始推理")
        self.btn_tuili.clicked.connect(self.kaishi_tuili)
        self.btn_tuili.setEnabled(False)
        self.btn_qingchu = QPushButton("🗑️ 清除")
        self.btn_qingchu.clicked.connect(self.qingchu_jieguo)

        for b, css in [
            (self.btn_dakai, "background:#4CAF50;color:white;border-radius:4px;padding:6px 16px;"),
            (self.btn_tuili,  "background:#2196F3;color:white;border-radius:4px;padding:6px 16px;"),
            (self.btn_qingchu,"background:#f44336;color:white;border-radius:4px;padding:6px 16px;"),
        ]:
            b.setMinimumHeight(32)
            b.setStyleSheet(css)
            ctrl.addWidget(b)

        left_v.addWidget(self._mianban("🎮 交互控制", ctrl))
        splitter.addWidget(left)

        # ===== 右侧：模型+图例+结果 =====
        right = QWidget()
        right_v = QVBoxLayout(right)

        mv = QVBoxLayout()
        mv.addWidget(QLabel("<b>分类模型（单选）:</b>"))
        self.cmb_fenlei = QComboBox()
        self.cmb_fenlei.setMinimumHeight(28)
        mv.addWidget(self.cmb_fenlei)

        mv.addWidget(QLabel("<b>分割模型（单选）:</b>"))
        self.cmb_fenge = QComboBox()
        self.cmb_fenge.setMinimumHeight(28)
        mv.addWidget(self.cmb_fenge)

        self.btn_shuaxin = QPushButton("🔄 刷新模型列表（仅扫描目录）")
        self.btn_shuaxin.clicked.connect(self._saomiao_moxing)
        mv.addWidget(self.btn_shuaxin)

        right_v.addWidget(self._mianban("🤖 模型配置（按需加载）", mv))

        # 图例
        self.tuli = FenGeTuLi()
        self.tuli.shezhi_meta(self.ban, self.mingcheng)
        self.tuli.kejian_gaibian.connect(self._kejian_gaibian)
        tl = QVBoxLayout()
        tl.addWidget(self.tuli)
        right_v.addWidget(self._mianban("🎨 分割图例与像素占比", tl))

        # 信息
        self.lbl_xinxi = QLabel("图像信息：-")
        self.lbl_xinxi.setStyleSheet("color:#444; padding:6px;")
        right_v.addWidget(self.lbl_xinxi)

        # Tabs
        self.tabs = QTabWidget()

        self.txt_baogao = QTextEdit()
        self.txt_baogao.setReadOnly(True)
        self.tabs.addTab(self.txt_baogao, "📋 文本报告")

        self.tbl_topk = QTableWidget(0, 3)
        self.tbl_topk.setHorizontalHeaderLabels(["Rank", "类别", "Score"])
        self.tbl_topk.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_topk.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabs.addTab(self.tbl_topk, "🏷️ Top-5 详情")


        chart_w = QWidget()
        chart_l = QVBoxLayout(chart_w)
        self.tubiao = FenleiTongjiTu(chart_w, width=4.5, height=3)
        chart_l.addWidget(self.tubiao)
        self.tabs.addTab(chart_w, "📊 图表")


        right_v.addWidget(self.tabs, stretch=2)

        self.pbar = QProgressBar()
        self.pbar.setVisible(False)
        self.pbar.setAlignment(Qt.AlignCenter)
        right_v.addWidget(self.pbar)

        self.lbl_zhuangtai = QLabel("系统就绪")
        self.lbl_zhuangtai.setStyleSheet("color: gray; padding: 5px;")
        right_v.addWidget(self.lbl_zhuangtai)

        splitter.addWidget(right)
        splitter.setSizes([1100, 500])

        # 空状态
        self.view_yuantu.shezhi_tishi("拖拽/打开图像后显示")
        self.view_mask.shezhi_tishi("推理后显示多类掩码")
        self.view_jieguo.shezhi_tishi("推理后显示叠加或抠图结果")

    def _chuangjian_caidan(self):
        menubar = self.menuBar()

        m_file = menubar.addMenu("文件")
        m_file.addAction(QAction("打开图像", self, shortcut="Ctrl+O", triggered=self.dakai_tupian))
        m_file.addAction(QAction("保存结果", self, shortcut="Ctrl+S", triggered=self.baocun_jieguo))
        m_file.addSeparator()
        m_file.addAction(QAction("退出", self, shortcut="Ctrl+Q", triggered=self.close))

        m_tool = menubar.addMenu("工具")
        m_tool.addAction(QAction("批量处理文件夹...", self, triggered=self.dakai_piliang_duihua))

    # ---------- 模型扫描 ----------
    def _saomiao_moxing(self):
        self.cmb_fenlei.clear()
        self.cmb_fenge.clear()
        self.cmb_fenlei.addItem("（不使用分类）")
        self.cmb_fenge.addItem("（不使用分割）")

        base = "models"
        fenlei_dir = os.path.join(base, "classification")
        fenge_dir = os.path.join(base, "segmentation")

        def scan_dir(p: str) -> Dict[str, str]:
            d = {}
            if not os.path.exists(p):
                return d
            for name in sorted(os.listdir(p)):
                full = os.path.join(p, name)
                if os.path.isdir(full):
                    d[name] = full
            return d

        self.fenlei_moxing = scan_dir(fenlei_dir)
        self.fenge_moxing = scan_dir(fenge_dir)

        for name in self.fenlei_moxing:
            self.cmb_fenlei.addItem(name)
        for name in self.fenge_moxing:
            self.cmb_fenge.addItem(name)

        if not you_paddlex:
            self.lbl_zhuangtai.setText("未检测到 PaddleX，仅演示界面。")
        else:
            self.lbl_zhuangtai.setText(f"模型目录扫描完成：Cls {len(self.fenlei_moxing)} | Seg {len(self.fenge_moxing)}")

    # ---------- 图像 ----------
    def dakai_tupian(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图像", "", "Image Files (*.png *.jpg *.jpeg *.bmp);;All Files (*)"
        )
        if not path:
            return

        img = cv_duqu_anquan(path)
        if img is None:
            QMessageBox.critical(self, "错误", "无法读取图像（可能中文路径/损坏）")
            return

        self.dangqian_tupian = path
        self.yuantu = img
        self.dangqian_label_map = None

        # 重置可见性/图例
        self.kejian_lei = {}
        self.tuli.kejian = {}
        self.tuli.gengxin_tongji({})

        self.view_yuantu.shezhi_tupian(img)
        self.view_mask.shezhi_tishi("等待推理生成多类掩码…")
        self.view_jieguo.shezhi_tishi("等待推理生成叠加/抠图…")
        self.btn_tuili.setEnabled(True)

        self.txt_baogao.clear()
        self.tbl_topk.setRowCount(0)
        if you_tubiao:
            self.tubiao.xianshi_kong("等待推理结果...")

        h, w = img.shape[:2]
        self.lbl_xinxi.setText(f"图像：{w}×{h} | 分类耗时：- | 分割耗时：- | 掩码覆盖率：-")
        self.lbl_zhuangtai.setText(f"✅ 已加载：{os.path.basename(path)}")

    # ---------- 推理 ----------
    def kaishi_tuili(self):
        if not you_paddlex:
            QMessageBox.warning(self, "提示", "未安装 PaddleX，无法推理。")
            return
        if not self.dangqian_tupian or self.yuantu is None:
            QMessageBox.warning(self, "提示", "请先加载图像！")
            return
        if self.tuili_xiancheng is not None and self.tuili_xiancheng.isRunning():
            QMessageBox.information(self, "提示", "推理正在进行中，请稍候。")
            return

        fenlei_name = self.cmb_fenlei.currentText().strip()
        fenge_name = self.cmb_fenge.currentText().strip()
        fenlei_path = None if fenlei_name.startswith("（不使用") else self.fenlei_moxing.get(fenlei_name)
        fenge_path = None if fenge_name.startswith("（不使用") else self.fenge_moxing.get(fenge_name)

        if not fenlei_path and not fenge_path:
            QMessageBox.warning(self, "提示", "请至少选择分类或分割模型！")
            return

        self.btn_tuili.setEnabled(False)
        self.pbar.setVisible(True)
        self.pbar.setValue(0)
        self.lbl_zhuangtai.setText("开始推理…")

        self.tuili_xiancheng = TuiLiXianCheng(self.dangqian_tupian, fenlei_path, fenge_path)
        self.tuili_xiancheng.jindu.connect(self._jindu, Qt.QueuedConnection)
        self.tuili_xiancheng.wancheng.connect(self._wancheng, Qt.QueuedConnection)
        self.tuili_xiancheng.cuowu.connect(self._cuowu, Qt.QueuedConnection)
        self.tuili_xiancheng.start()

    def _jindu(self, msg: str, val: int):
        if self.zhengzai_qingchu:
            return
        self.lbl_zhuangtai.setText(msg)
        self.pbar.setValue(val)

    def _cuowu(self, msg: str):
        if self.zhengzai_qingchu:
            return
        self.pbar.setVisible(False)
        self.btn_tuili.setEnabled(True)
        self.lbl_zhuangtai.setText("推理失败")
        QMessageBox.critical(self, "推理错误", msg)

    def _wancheng(self, res: dict):
        if self.zhengzai_qingchu or self.yuantu is None or self.dangqian_tupian is None:
            return

        self.pbar.setVisible(False)
        self.btn_tuili.setEnabled(True)
        self.lbl_zhuangtai.setText("✅ 推理完成")

        baogao = ["<h3>推理结果报告</h3>"]
        fenlei_haoshi = "-"
        fenge_haoshi = "-"
        fenge_fugai = "-"

        # ===== 分类 =====
        self.tbl_topk.setRowCount(0)
        if res.get("fenlei"):
            pred = res["fenlei"]["pred"]
            t = res["fenlei"].get("time", 0.0)
            fenlei_haoshi = f"{t:.3f}s"
            lst = quchu_fenlei_list(pred)
            baogao.append("<h4>分类结果</h4><ul>")
            if lst:
                top1 = lst[0]
                top1_ming = str(top1.get("category", "Unknown"))
                top1_fen = float(top1.get("score", 0.0))
                baogao.append(f"<li><b>Top-1</b>: {top1_ming}（score={top1_fen:.4f}）耗时：{t:.3f}s</li>")
                baogao.append("</ul>")

                for i, item in enumerate(lst[:5], start=1):
                    r = self.tbl_topk.rowCount()
                    self.tbl_topk.insertRow(r)
                    self.tbl_topk.setItem(r, 0, QTableWidgetItem(str(i)))
                    self.tbl_topk.setItem(r, 1, QTableWidgetItem(str(item.get("category", "Unknown"))))
                    self.tbl_topk.setItem(r, 2, QTableWidgetItem(f"{float(item.get('score', 0.0)):.4f}"))

                if you_tubiao:
                    self.tubiao.tu_top1_vs_qita(top1_ming, top1_fen)
            else:
                baogao.append("<li style='color:red'>分类返回为空或格式不兼容</li></ul>")
                if you_tubiao:
                    self.tubiao.xianshi_kong("无分类数据")
        else:
            baogao.append("<h4>分类结果</h4><p>未执行分类模型</p>")
            if you_tubiao:
                self.tubiao.xianshi_kong("未执行分类")

        # ===== 分割 =====
        if res.get("fenge"):
            pred = res["fenge"]["pred"]
            t = res["fenge"].get("time", 0.0)
            fenge_haoshi = f"{t:.3f}s"
            label_map = quchu_label_map(pred)

            baogao.append("<h4>分割结果</h4><ul>")
            if label_map is None:
                baogao.append("<li style='color:red'>未解析到 label_map（返回格式不兼容）</li></ul>")
                self.view_mask.shezhi_tishi("未获得可显示的分割结果")
                self.view_jieguo.shezhi_tishi("未获得可显示的分割结果")
                self.tuli.gengxin_tongji({})
                self.dangqian_label_map = None
            else:
                self.dangqian_label_map = label_map.astype(np.int32)
                baogao.append(f"<li>分割成功，耗时：{t:.3f}s</li></ul>")

                mx = int(np.max(self.dangqian_label_map)) if self.dangqian_label_map.size else 0
                if mx + 1 > len(self.ban):
                    self.ban = diaose_ban(mx + 1)
                    self.tuli.shezhi_meta(self.ban, self.mingcheng)

                self.kejian_lei = {int(c): True for c in np.unique(self.dangqian_label_map).tolist()}
                self.tuli.kejian = dict(self.kejian_lei)

                self._gengxin_fenge_shitu()
                fenge_fugai = f"{(self.dangqian_label_map > 0).mean() * 100:.2f}%"
        else:
            baogao.append("<h4>分割结果</h4><p>未执行分割模型</p>")

        self.txt_baogao.setHtml("\n".join(baogao))

        h, w = self.yuantu.shape[:2]
        self.lbl_xinxi.setText(
            f"图像：{w}×{h} | 分类耗时：{fenlei_haoshi} | 分割耗时：{fenge_haoshi} | 掩码覆盖率：{fenge_fugai}"
        )

    # ---------- 分割显示逻辑 ----------
    def _kejian_gaibian(self, kejian: dict):
        if self.zhengzai_qingchu:
            return
        self.kejian_lei = kejian or {}
        if self.dangqian_label_map is not None:
            self._gengxin_fenge_shitu()

    def _touming_gaibian(self, v: int):
        if self.zhengzai_qingchu:
            return
        self.lbl_touming.setText(f"{v}%")
        if self.dangqian_label_map is not None and not self.chk_koutu.isChecked():
            self._gengxin_fenge_shitu()

    def _koutu_qiehuan(self):
        if self.zhengzai_qingchu:
            return
        self.slider_touming.setEnabled(not self.chk_koutu.isChecked())
        if self.dangqian_label_map is not None:
            self._gengxin_fenge_shitu()

    def _gengxin_fenge_shitu(self):
        if self.zhengzai_qingchu or self.dangqian_label_map is None or self.yuantu is None:
            return

        mask_color, tongji = huizhi_biaoqian_tu(self.dangqian_label_map, self.ban, self.kejian_lei)
        self.view_mask.shezhi_tupian(mask_color)
        self.tuli.shezhi_meta(self.ban, self.mingcheng)
        self.tuli.gengxin_tongji(tongji)

        # 可见区域
        keshui = np.zeros_like(self.dangqian_label_map, dtype=bool)
        for cid, on in (self.kejian_lei or {}).items():
            if on and cid != 0:
                keshui |= (self.dangqian_label_map == cid)

        if self.chk_koutu.isChecked():
            black = np.zeros_like(self.yuantu)
            koutu = np.where(keshui[..., None], self.yuantu, black)
            self.view_jieguo.shezhi_tupian(koutu)
        else:
            alpha = self.slider_touming.value() / 100.0
            overlay = cv2.addWeighted(self.yuantu, 1 - alpha, mask_color, alpha, 0)
            self.view_jieguo.shezhi_tupian(overlay)

    # ---------- 清除/保存/批处理 ----------
    def qingchu_jieguo(self):
        self.zhengzai_qingchu = True
        try:
            # 阻断信号，避免清除过程中触发更新
            self.slider_touming.blockSignals(True)
            self.chk_koutu.blockSignals(True)
            self.tuli.blockSignals(True)

            # 停止线程（避免 finished 回来更新 UI）
            if self.tuili_xiancheng is not None:
                if self.tuili_xiancheng.isRunning():
                    self.tuili_xiancheng.quit()
                    self.tuili_xiancheng.wait()
                self.tuili_xiancheng = None

            # 重置数据
            self.dangqian_tupian = None
            self.yuantu = None
            self.dangqian_label_map = None
            self.kejian_lei = {}
            self.tuli.kejian = {}

            # 左侧
            self.view_yuantu.shezhi_tishi("拖拽/打开图像后显示")
            self.view_mask.shezhi_tishi("推理后显示多类掩码")
            self.view_jieguo.shezhi_tishi("推理后显示叠加或抠图结果")

            # 右侧
            self.txt_baogao.clear()
            self.tbl_topk.setRowCount(0)
            self.tuli.gengxin_tongji({})
            if you_tubiao:
                self.tubiao.xianshi_kong("等待推理结果...")

            # 控件
            self.slider_touming.setValue(40)
            self.lbl_touming.setText("40%")
            self.chk_koutu.setChecked(False)
            self.slider_touming.setEnabled(True)

            # 按钮/状态
            self.btn_tuili.setEnabled(False)
            self.pbar.setVisible(False)
            self.pbar.setValue(0)
            self.lbl_xinxi.setText("图像信息：-")
            self.lbl_zhuangtai.setText("已清除，等待加载图像")

        finally:
            self.tuli.blockSignals(False)
            self.chk_koutu.blockSignals(False)
            self.slider_touming.blockSignals(False)
            self.zhengzai_qingchu = False

    def baocun_jieguo(self):
        if self.yuantu is None:
            QMessageBox.warning(self, "提示", "请先加载图像。")
            return

        save_dir = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if not save_dir:
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        if self.dangqian_label_map is None:
            QMessageBox.information(self, "提示", "当前没有分割结果，仅保存报告（如有）。")
            with open(os.path.join(save_dir, f"report_{ts}.html"), "w", encoding="utf-8") as f:
                f.write(self.txt_baogao.toHtml())
            return

        mask_color, _ = huizhi_biaoqian_tu(self.dangqian_label_map, self.ban, self.kejian_lei)
        alpha = self.slider_touming.value() / 100.0
        overlay = cv2.addWeighted(self.yuantu, 1 - alpha, mask_color, alpha, 0)

        keshui = np.zeros_like(self.dangqian_label_map, dtype=bool)
        for cid, on in (self.kejian_lei or {}).items():
            if on and cid != 0:
                keshui |= (self.dangqian_label_map == cid)
        black = np.zeros_like(self.yuantu)
        koutu = np.where(keshui[..., None], self.yuantu, black)

        cv_baocun_anquan(os.path.join(save_dir, f"掩码图_{ts}.png"), mask_color)
        cv_baocun_anquan(os.path.join(save_dir, f"叠加图_{ts}.png"), overlay)
        cv_baocun_anquan(os.path.join(save_dir, f"抠图_{ts}.png"), koutu)

        with open(os.path.join(save_dir, f"report_{ts}.html"), "w", encoding="utf-8") as f:
            f.write(self.txt_baogao.toHtml())

        QMessageBox.information(self, "成功", "已保存：彩色掩码、叠加图、抠图、HTML报告")

    def dakai_piliang_duihua(self):
        if not you_paddlex:
            QMessageBox.warning(self, "提示", "未安装 PaddleX，无法批量处理。")
            return

        fenlei_name = self.cmb_fenlei.currentText().strip()
        fenge_name = self.cmb_fenge.currentText().strip()
        fenlei_path = None if fenlei_name.startswith("（不使用") else self.fenlei_moxing.get(fenlei_name)
        fenge_path = None if fenge_name.startswith("（不使用") else self.fenge_moxing.get(fenge_name)
        if not fenlei_path and not fenge_path:
            QMessageBox.warning(self, "提示", "请至少选择分类或分割模型（用于批处理）")
            return

        input_dir = QFileDialog.getExistingDirectory(self, "选择输入文件夹")
        if not input_dir:
            return
        output_dir = QFileDialog.getExistingDirectory(self, "选择输出文件夹")
        if not output_dir:
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("批量处理中…")
        dlg.resize(420, 160)
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel(f"输入：{os.path.basename(input_dir)}"))
        pbar = QProgressBar()
        v.addWidget(pbar)
        btn = QPushButton("关闭")
        v.addWidget(btn)
        btn.setEnabled(False)

        def do_batch():
            try:
                exts = (".jpg", ".jpeg", ".png", ".bmp")
                files = [f for f in os.listdir(input_dir) if os.path.splitext(f)[1].lower() in exts]
                if not files:
                    QMessageBox.information(self, "提示", "文件夹内没有图片")
                    dlg.close()
                    return

                cls_model = pdx.load_model(fenlei_path) if fenlei_path else None
                seg_model = pdx.load_model(fenge_path) if fenge_path else None

                csv_path = os.path.join(output_dir, "batch_report.csv")
                with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                    wcsv = csv.writer(f)
                    wcsv.writerow(["文件名", "分类Top1", "分类Score", "分类耗时(s)", "分割输出", "分割耗时(s)"])

                    total = len(files)
                    for i, fn in enumerate(files, start=1):
                        img_path = os.path.join(input_dir, fn)
                        t_cls, t_seg = "-", "-"
                        top1_cat, top1_score = "-", "-"
                        seg_out = "-"

                        if cls_model:
                            t0 = time.time()
                            pred = cls_model.predict(img_path)
                            t_cls = f"{time.time() - t0:.3f}"
                            lst = quchu_fenlei_list(pred)
                            if lst:
                                top1_cat = str(lst[0].get("category", "-"))
                                top1_score = f"{float(lst[0].get('score', 0.0)):.4f}"

                        if seg_model:
                            t0 = time.time()
                            pred = seg_model.predict(img_path)
                            t_seg = f"{time.time() - t0:.3f}"
                            lm = quchu_label_map(pred)
                            if lm is not None:
                                orig = cv_duqu_anquan(img_path)
                                if orig is not None:
                                    mask = np.zeros_like(orig)
                                    mask[lm > 0] = [0, 0, 255]
                                    overlay = cv2.addWeighted(orig, 0.6, mask, 0.4, 0)
                                    out_name = f"{os.path.splitext(fn)[0]}_seg.png"
                                    cv_baocun_anquan(os.path.join(output_dir, out_name), overlay)
                                    seg_out = out_name

                        wcsv.writerow([fn, top1_cat, top1_score, t_cls, seg_out, t_seg])
                        pbar.setValue(int(i / total * 100))
                        QApplication.processEvents()

                QMessageBox.information(self, "完成", f"批处理完成\n报告：{csv_path}\n输出：{output_dir}")
            finally:
                btn.setEnabled(True)

        QTimer.singleShot(50, do_batch)
        btn.clicked.connect(dlg.close)
        dlg.exec_()


if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 9))

    win = YuleiShibieXitong()
    win.show()
    sys.exit(app.exec_())
