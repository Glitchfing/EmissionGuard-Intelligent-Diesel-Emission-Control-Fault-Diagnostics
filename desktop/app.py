"""Optional PySide6 sensor explorer for generated or imported sensor CSVs."""
import sys
from pathlib import Path
import pandas as pd
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
    QPushButton,QLabel,QFileDialog,QComboBox,QTableWidget,QTableWidgetItem,QSplitter)
from PySide6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("EmissionGuard | Aftertreatment Analytics"); self.resize(1200,800)
        self.frame=None
        root=QWidget(); layout=QVBoxLayout(root)
        banner=QLabel("SIMULATED DATA / RESEARCH PROTOTYPE — NOT FOR ENGINE CONTROL OR SAFETY DECISIONS")
        banner.setStyleSheet("background:#7c2d12;color:white;padding:10px;font-weight:bold")
        layout.addWidget(banner)
        bar=QHBoxLayout(); self.path=QLabel("No dataset loaded"); load=QPushButton("Load sensor CSV"); load.clicked.connect(self.load_csv)
        self.run=QComboBox(); self.run.currentTextChanged.connect(self.refresh)
        self.channel=QComboBox(); self.channel.currentTextChanged.connect(self.plot_channel)
        bar.addWidget(load); bar.addWidget(self.path); bar.addWidget(QLabel("Run:")); bar.addWidget(self.run)
        bar.addWidget(QLabel("Signal:")); bar.addWidget(self.channel); layout.addLayout(bar)
        self.summary=QLabel("Load data/raw/sensors.csv or an external CSV with the documented schema.")
        layout.addWidget(self.summary)
        split=QSplitter(Qt.Vertical)
        self.figure=Figure(figsize=(9,3)); self.canvas=FigureCanvasQTAgg(self.figure); split.addWidget(self.canvas)
        self.table=QTableWidget(); split.addWidget(self.table); layout.addWidget(split)
        self.setCentralWidget(root)
    def load_csv(self):
        path,_=QFileDialog.getOpenFileName(self,"Open sensor CSV",str(Path.cwd()),"CSV (*.csv)")
        if not path:return
        try:
            self.frame=pd.read_csv(path)
            required={"run_id","timestamp_s","dpf_dp_kpa","nox_in_ppm","nox_out_ppm"}
            missing=required-set(self.frame.columns)
            if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
            self.run.clear(); self.run.addItems(sorted(self.frame.run_id.astype(str).unique()))
            numeric=[c for c in self.frame.select_dtypes(include="number").columns if c!="timestamp_s"]
            self.channel.clear(); self.channel.addItems(numeric)
            self.path.setText(path); self.refresh()
        except Exception as exc: self.summary.setText(f"Could not load file: {exc}")
    def refresh(self):
        if self.frame is None or not self.run.currentText():return
        d=self.frame[self.frame.run_id.astype(str)==self.run.currentText()].head(500)
        self.table.setRowCount(len(d)); self.table.setColumnCount(len(d.columns)); self.table.setHorizontalHeaderLabels(list(d.columns))
        for i,row in enumerate(d.itertuples(index=False,name=None)):
            for j,value in enumerate(row): self.table.setItem(i,j,QTableWidgetItem(str(value)))
        self.summary.setText(f"Run {self.run.currentText()}: displaying up to 500 raw observations. Charts are descriptive, not fault verdicts.")
        self.plot_channel()
    def plot_channel(self):
        if self.frame is None or not self.run.currentText() or not self.channel.currentText():return
        d=self.frame[self.frame.run_id.astype(str)==self.run.currentText()]
        self.figure.clear(); ax=self.figure.add_subplot(111)
        ax.plot(d["timestamp_s"],d[self.channel.currentText()],linewidth=1)
        ax.set_title(self.channel.currentText()); ax.set_xlabel("Elapsed time (s)"); ax.grid(True,alpha=.25)
        self.figure.tight_layout(); self.canvas.draw_idle()

if __name__=="__main__":
    app=QApplication(sys.argv); window=MainWindow(); window.show(); sys.exit(app.exec())
