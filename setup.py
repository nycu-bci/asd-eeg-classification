"""
Setup script for asd_eeg_framework.

[English]
This package provides a deep learning framework for ASD EEG classification,
including architecture definitions, XAI analysis tools, and ablation study scripts.

Installation:
    pip install -e .

Usage:
    Once installed, you can import modules from any directory:
        from initializer.run_initializer import initialize_run
        from initializer.model_initializer import initialize_model
        from pilot.pilot_train import Pilot
        from utils.split_plan import create_split_plan

Development Workflow:
    1. Editable Mode: Installing with 'pip install -e .' creates a symbolic link.
       Any changes made to the source code (e.g., in models/ or utils/) are 
       immediately reflected without requiring re-installation.
    
    2. Adding New Modules: If you add a new directory, simply place an empty 
       '__init__.py' file inside it. The package will automatically recognize 
       the new module in future imports.

[中文說明]
此套件提供用於 ASD EEG 分類的深度學習框架，包含模型架構定義、XAI 分析工具與消融實驗腳本。

安裝方式：
    pip install -e .

使用說明：
    安裝後，您可以從任何目錄直接匯入模組：
        from initializer.run_initializer import initialize_run
        from initializer.model_initializer import initialize_model
        from pilot.pilot_train import Pilot
        from utils.split_plan import create_split_plan

開發流程建議：
    1. 編輯模式：使用 'pip install -e .' 安裝會建立連結。對原始碼（如 models/ 或 utils/）
       所做的任何修改會立即生效，無需重新安裝。
    
    2. 新增模組：若您新增資料夾，只需在其中放入一個空的 '__init__.py' 檔案，
       套件即可自動識別並支援匯入。
"""

from pathlib import Path
from setuptools import setup, find_packages

setup(
    name="asd_eeg_framework",
    version="0.1.0",
    author="poshiang",
    description="Deep learning framework for ASD EEG classification",
    long_description=Path("README.md").read_text() if Path("README.md").exists() else "",
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        
    ],
)
