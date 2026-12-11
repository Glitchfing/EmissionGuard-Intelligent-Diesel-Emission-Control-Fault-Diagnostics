"""Optional PySide6 desktop viewer for generated or imported sensor CSVs."""
import sys
from pathlib import Path
import pandas as pd
from PySide6.QtWidgets import QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QPushButton,QLabel,QFileDialog,QComboBox,QTableWidget,QTableWidgetItem
from PySide6.QtCore import Qt

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("EmissionGuard | Aftertreatment Analytics"); self.resize(1100,700)
        self.frame=None
        root=QWidget(); layout=QVBoxLayout(root)
        banner=QLabel("SIMULATED DATA / RESEARCH PROTOTYPE — NOT FOR ENGINE CONTROL OR SAFETY DECISIONS")
        banner.setStyleSheet("background:#7c2d12;color:white;padding:10px;font-weight:bold")
        layout.addWidget(banner)
        bar=QHBoxLayout(); self.path=QLabel("No dataset loaded"); load=QPushButton("Load sensor CSV"); load.clicked.connect(self.load_csv)
        self.run=QComboBox(); self.run.currentTextChanged.connect(self.refresh)
        bar.addWidget(load); bar.addWidget(self.path); bar.addWidget(QLabel("Run:")); bar.addWidget(self.run); layout.addLayout(bar)
        self.summary=QLabel("Load data/raw/sensors.csv or an external CSV with the documented schema.")
        layout.addWidget(self.summary)
        self.table=QTableWidget(); layout.addWidget(self.table); self.setCentralWidget(root)
    def load_csv(self):
        path,_=QFileDialog.getOpenFileName(self,"Open sensor CSV",str(Path.cwd()),"CSV (*.csv)")
        if not path:return
        try:
            self.frame=pd.read_csv(path); required={"run_id","timestamp_s","dpf_dp_kpa","nox_in_ppm","nox_out_ppm"}
            missing=required-set(self.frame.columns)
            if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
            self.run.clear(); self.run.addItems(sorted(self.frame.run_id.astype(str).unique()))
            self.path.setText(path); self.refresh()
        except Exception as exc: self.summary.setText(f"Could not load file: {exc}")
    def refresh(self):
        if self.frame is None or not self.run.currentText():return
        d=self.frame[self.frame.run_id.astype(str)==self.run.currentText()].head(500)
        self.table.setRowCount(len(d)); self.table.setColumnCount(len(d.columns)); self.table.setHorizontalHeaderLabels(list(d.columns))
        for i,row in enumerate(d.itertuples(index=False,name=None)):
            for j,value in enumerate(row): self.table.setItem(i,j,QTableWidgetItem(str(value)))
        self.summary.setText(f"Showing {len(d)} rows. Values are raw sensor observations; diagnostic modelling is available through the CLI pipeline.")

if __name__=="__main__":
    app=QApplication(sys.argv); window=MainWindow(); window.show(); sys.exit(app.exec())
