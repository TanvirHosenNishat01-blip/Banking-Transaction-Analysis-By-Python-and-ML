import tkinter as tk
from tkinter import messagebox
from zipfile import BadZipFile

from src.analysis import Study
from src.dashboard import Dashboard



def main():

    root = tk.Tk()
    try:

        study = Study()
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        messagebox.showerror("Experiment unavailable",
                             f"{error}\n\nFrom the project folder run: python -m src.experiment", parent=root)
        study = None

    Dashboard(root, study)
    root.mainloop()


if __name__ == "__main__":
    main()
