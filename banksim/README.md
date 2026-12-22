# BankSim Transaction Studio

Manage sample transactions and compare KNN and K-means fraud detection results on the [BankSim dataset](https://www.kaggle.com/datasets/ealaxi/banksim1).

Use Python 3.12 or 3.13 with Tkinter. Run the commands from the project folder. The dataset and model results are included.

## Linux (Debian/Ubuntu)

```bash
sudo apt install python3 python3-venv python3-tk libgomp1
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

## Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```
