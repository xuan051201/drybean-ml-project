@echo off
chcp 65001 >nul
echo 正在启动 Dry Bean 分类展示平台...
echo 浏览器将自动打开 http://localhost:8501
echo 按 Ctrl+C 可停止服务
streamlit run app.py
