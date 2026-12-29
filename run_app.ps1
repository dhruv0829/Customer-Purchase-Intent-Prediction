$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv is required. Install uv, then rerun this script." }
uv sync --python 3.10
uv run streamlit run frontend\app.py
