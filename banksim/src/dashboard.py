import tkinter as tk
from tkinter import font as tkfont, messagebox, ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from .records import Transaction, TransactionManager, FIELDS, CATEGORIES
from .charts import activity, model_chart, BG, WHITE, NAVY, GREEN, DARK, MINT, TEXT, MUTED, BORDER, RED

FONT = "Helvetica"

PAGES = {"Overview": "Transaction overview", "KNN evaluation": "KNN evaluation",
         "Cluster analysis": "Cluster analysis",
         "Manage transactions": "Manage transactions"}


def label(parent, text, size=10, bold=False, color=TEXT, bg=WHITE, **opts):
    return tk.Label(parent, text=text, font=(FONT, size, "bold" if bold else "normal"),
                    fg=color, bg=bg, anchor="w", justify="left", **opts)


def card(parent):
    return tk.Frame(parent, background=WHITE, highlightthickness=1, highlightbackground=BORDER)


def button(parent, text, action, primary=False):
    return tk.Button(parent, text=text, command=action, relief="flat", highlightthickness=0, bd=0, cursor="hand2",
                     padx=12, pady=6, bg=DARK if primary else MINT, fg=WHITE if primary else DARK,
                     activebackground=GREEN, activeforeground=WHITE, font=(FONT, 10))


def choice(parent, values, initial, callback, width=19):
    field = ttk.Combobox(parent, values=values, width=width, state="readonly")
    field.set(initial)
    field.bind("<<ComboboxSelected>>", lambda event: callback(field.get()))
    return field


class Dashboard:

    def __init__(self, root, study, manager=None):
        global FONT
        families = {name.casefold(): name for name in tkfont.families(root)}
        FONT = next((families[name] for name in ("inter", "segoe ui", "dejavu sans", "helvetica", "arial")
                     if name in families), "Helvetica")
        tkfont.nametofont("TkDefaultFont", root).configure(family=FONT, size=10)
        self.root, self.study = root, study
        self.manager = manager if manager is not None else TransactionManager()
        self.record_error = None
        try:
            self.manager.load()
        except (OSError, ValueError) as error:
            self.record_error = str(error)
        root.title("BankSim • Transaction Studio")
        root.configure(bg=BG)
        width = min(1260, root.winfo_screenwidth() - 35)
        height = min(820, root.winfo_screenheight() - 75)
        root.geometry(f"{width}x{height}")
        root.minsize(min(width, 900), min(height, 650))

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TCombobox", padding=5, fieldbackground=WHITE, bordercolor=BORDER)
        style.configure("Model.Horizontal.TProgressbar", background=GREEN, troughcolor=MINT, bordercolor=BORDER, lightcolor=GREEN, darkcolor=GREEN)
        style.configure("Treeview", rowheight=27, background=WHITE, fieldbackground=WHITE,
                        borderwidth=0, foreground=TEXT, font=(FONT, 9))
        style.configure("Treeview.Heading", background=BG, foreground=DARK, relief="flat",
                        font=(FONT, 9, "bold"))
        style.map("Treeview", background=[("selected", MINT)], foreground=[("selected", DARK)])

        sidebar = tk.Frame(root, width=202, bg=NAVY)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        symbol = tk.Canvas(sidebar, width=56, height=32, bg=NAVY, highlightthickness=0)
        symbol.pack(anchor="w", padx=20, pady=(26, 5))
        for i, height in enumerate((11, 20, 15, 28, 22)):
            symbol.create_rectangle(2+9*i, 31-height, 8+9*i, 31, fill=MINT if i==3 else "#0AA43E", outline="")
        label(sidebar, "BankSim", 22, True, WHITE, NAVY).pack(anchor="w", padx=17, pady=(0, 22))
        self.nav = {}
        for name in PAGES:
            item = tk.Button(sidebar, text=name, anchor="w", font=(FONT, 11), relief="flat",
                             bd=0, highlightthickness=0, padx=14, pady=7, cursor="hand2", activebackground=DARK,
                             activeforeground=WHITE, command=lambda p=name: self.open(p))
            item.pack(fill="x", padx=10, pady=2)
            self.nav[name] = item

        main = tk.Frame(root, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        bar = tk.Frame(main, bg=WHITE, padx=22, pady=8)
        bar.pack(fill="x")
        self.page_title = label(bar, "", 19, True)
        self.page_title.pack(side="left")
        self.content = tk.Frame(main, bg=BG, padx=20, pady=12)
        self.content.pack(fill="both", expand=True)
        self.canvas = None
        self.open("Overview" if study is not None else "Manage transactions")


    def open(self, page):
        if page not in PAGES:
            messagebox.showerror("Invalid action", "Choose an available page.", parent=self.root)
            return
        if self.study is None and page != "Manage transactions":
            messagebox.showerror("Experiment unavailable", "Run python -m src.experiment to rebuild the study.", parent=self.root)
            return
        self.page = page
        self.canvas = None

        for child in self.content.winfo_children():
            child.destroy()
        for key, item in self.nav.items():
            item.configure(bg=GREEN if key == page else NAVY, fg=WHITE if key == page else "#B5C0BC")
        self.page_title.configure(text=PAGES[page])
        if page == "Overview":
            self.overview()
        elif page == "Manage transactions":
            self.manage_page()
        else:
            self.model_page({"KNN evaluation": "KNN", "Cluster analysis": "K-means"}[page])


    def metrics(self, entries):
        row = tk.Frame(self.content, bg=BG)
        row.pack(fill="x", pady=(0, 10))
        for i, (name, value, note) in enumerate(entries):
            row.columnconfigure(i, weight=1, uniform="metric")
            box = card(row)
            box.grid(row=0, column=i, sticky="nsew", padx=(0, 7 if i < len(entries)-1 else 0))
            label(box, name, 9, True, MUTED).pack(anchor="w", padx=10, pady=(8, 0))
            label(box, value, 19, True, DARK).pack(anchor="w", padx=10)
            label(box, note, 9, color=MUTED).pack(anchor="w", padx=10, pady=(0, 8))


    def chart_panel(self, title, options, initial, draw):
        block = card(self.content)
        block.pack(fill="both", expand=True)
        top = tk.Frame(block, bg=WHITE, padx=12, pady=7)
        top.pack(fill="x")
        label(top, title, 13, True).pack(side="left")
        holder = tk.Frame(block, bg=WHITE, padx=6, pady=4)
        holder.pack(fill="both", expand=True)

        def redraw(option):
            if self.canvas:
                self.canvas.get_tk_widget().destroy()
                self.canvas.figure.clear()
            self.chart_name = option

            self.canvas = FigureCanvasTkAgg(draw(option), master=holder)
            widget = self.canvas.get_tk_widget()
            widget.pack(fill="both", expand=True)
            canvas = self.canvas

            def fit_chart():
                if self.canvas is canvas and widget.winfo_exists() and widget.winfo_width() > 10 and widget.winfo_height() > 10:
                    dpi = canvas.figure.dpi
                    canvas.figure.set_size_inches(widget.winfo_width() / dpi,
                                                   widget.winfo_height() / dpi, forward=False)
                    canvas.draw()
            widget.bind("<Map>", lambda event: widget.after_idle(fit_chart), add="+")
            widget.bind("<Configure>", lambda event: widget.after_idle(fit_chart), add="+")
        self.chart_choice = choice(top, options, initial, redraw, width=21)
        self.chart_choice.pack(side="right")
        redraw(initial)

    def research_splits(self):
        return self.study.info["splits"]


    def overview(self):
        q = self.study.info["quality"]
        self.metrics([("TRANSACTIONS", f"{q['rows']:,}", "Synthetic payments"),
                      ("FRAUD LABELS", f"{q['fraud']:,}", f"{q['fraud']/q['rows']:.2%} of transactions"),
                      ("CUSTOMERS", f"{q['customers']:,}", f"{q['merchants']} merchants")])
        strip = card(self.content)
        strip.pack(side="bottom", fill="x", pady=(8, 0))
        for i, (name, split) in enumerate(zip(("Training", "Validation", "Test"), self.research_splits())):
            strip.columnconfigure(i, weight=1, uniform="split")
            cell = tk.Frame(strip, bg=WHITE, padx=6, pady=6)
            cell.grid(row=0, column=i, sticky="ew")
            label(cell, name, 10, True, DARK).pack(anchor="w")
            label(cell, f"Days {split['start']}-{split['end']}   ·   {split['size']:,} rows", 9, color=MUTED).pack(anchor="w")
        self.chart_panel("Daily activity", ("Transactions", "Fraud rate"), "Transactions",
                         lambda v: activity(self.study, v))


    def model_page(self, name):
        m = self.study.metrics[name]
        pooled = self.study.oof_metrics[name]
        self.metrics([("PRECISION", f"{m['precision']:.2%}", f"OOF: {pooled['precision']:.2%}"),
                      ("RECALL", f"{m['recall']:.2%}", f"OOF: {pooled['recall']:.2%}"),
                      ("F1 SCORE", f"{m['f1']:.2%}", f"OOF: {pooled['f1']:.2%}"),
                      ("AVERAGE PRECISION", f"{m['ap']:.2%}", f"OOF: {pooled['ap']:.2%}")])
        options = ("Confusion matrix", "Precision-recall", "Metrics table")
        if name == "KNN":
            title = f"Holdout KNN | K = {self.study.info['knn']['k']} | majority voting"

        elif name == "K-means":
            title = f"Holdout K-means | K = {self.study.info['clusters']['k']} | threshold {self.study.threshold(name):.4f}"
            options = ("Confusion matrix", "Precision-recall", "Metrics table", "Cluster map", "Cluster summary")
        self.chart_panel(title, options, options[0], lambda view: model_chart(self.study, name, view))


    def manage_page(self):
        stats = card(self.content)
        stats.pack(fill="x", pady=(0, 7))
        self.record_summary = label(stats, "", 10, True, DARK)
        self.record_summary.pack(anchor="w", padx=10, pady=8)
        label(self.content, "Editable sample records · separate from model evaluation", 9,
              color=MUTED, bg=BG).pack(anchor="w", pady=(0, 5))
        form = card(self.content)
        form.pack(fill="x", pady=(0, 7))
        self.record_fields = {}
        for i, (field, title) in enumerate(zip(FIELDS, ("ID", "Day (0–179)", "Customer ID", "Merchant ID", "Category", "Amount", "Fraud (0/1)"))):
            col, row = i % 4, (i // 4) * 2
            form.columnconfigure(col, weight=1, uniform="field")
            label(form, title, 9, True, MUTED).grid(row=row, column=col, sticky="w", padx=7, pady=(5, 1))
            var = tk.StringVar()
            self.record_fields[field] = var
            if field in ("category", "fraud"):
                entry = ttk.Combobox(form, textvariable=var, values=CATEGORIES if field == "category" else ("0", "1"), state="readonly", width=12)
            else:
                entry = ttk.Entry(form, textvariable=var, width=12)
            entry.grid(row=row+1, column=col, sticky="ew", padx=7, pady=(0, 5))
        actions = tk.Frame(form, bg=WHITE)
        actions.grid(row=4, column=0, columnspan=4, sticky="ew", padx=5, pady=5)
        self.record_buttons = {}
        for name, action in (("Add", self.add_record), ("Update", self.update_record),
                             ("Delete", self.delete_record), ("Clear", self.clear_record),
                             ("Save", self.save_records), ("Load", self.load_records),
                             ("Restore samples", self.restore_records)):
            item = button(actions, name, action, name == "Add")
            item.pack(side="left", padx=2)
            self.record_buttons[name] = item
        search = tk.Frame(self.content, bg=BG)
        search.pack(fill="x", pady=(0, 6))
        self.record_query = ttk.Entry(search, width=25)
        self.record_query.pack(side="left")
        self.record_query.bind("<Return>", self.search_records)
        button(search, "Search", self.search_records).pack(side="left", padx=4)
        button(search, "View all", self.view_records).pack(side="left")
        block = card(self.content)
        block.pack(fill="both", expand=True)
        self.record_table = ttk.Treeview(block, columns=FIELDS, show="headings", selectmode="browse", height=5)
        for key, title, width in zip(FIELDS, ("ID", "Day", "Customer", "Merchant", "Category", "Amount", "Fraud"),
                                     (65, 40, 108, 108, 150, 75, 45)):
            self.record_table.heading(key, text=title)
            self.record_table.column(key, width=width, minwidth=30, anchor="center")
        scroll = ttk.Scrollbar(block, command=self.record_table.yview)
        self.record_table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.record_table.pack(fill="both", expand=True)
        self.record_table.bind("<<TreeviewSelect>>", self.select_record)
        self.record_table.tag_configure("fraud", foreground=RED)
        footer = tk.Frame(self.content, bg=BG)
        footer.pack(fill="x", pady=(5, 0))
        self.record_status = label(footer, "", 9, color=MUTED, bg=BG)
        self.record_status.pack(side="left")
        self.record_next = button(footer, "Next", lambda: self.record_turn(1))
        self.record_next.pack(side="right")
        self.record_prev = button(footer, "Previous", lambda: self.record_turn(-1))
        self.record_prev.pack(side="right", padx=4)
        self.record_offset = 0
        self.clear_record()
        self.search_records()
        if self.record_error:
            messagebox.showerror("Records unavailable", self.record_error + "\nUse Load or Restore samples.", parent=self.root)
            self.record_error = None

    def clear_record(self):
        for field, var in self.record_fields.items():
            var.set("0" if field == "fraud" else "")
        selected = self.record_table.selection()
        if selected:
            self.record_table.selection_remove(*selected)
        self.selected_record_id = None

    def select_record(self, event=None):
        selected = self.record_table.selection()
        if not selected:
            self.selected_record_id = None
            return
        try:
            record = self.manager.get(int(selected[0]))
            self.selected_record_id = record.row_id
            for field, value in record.to_dict().items():
                self.record_fields[field].set(str(value))
        except (ValueError, OSError) as error:
            messagebox.showerror("Transaction", str(error), parent=self.root)

    def form_record(self):
        return Transaction(**{field: var.get() for field, var in self.record_fields.items()})

    def selected_id(self):
        if self.selected_record_id is None:
            raise ValueError("Select a transaction first.")
        return self.selected_record_id

    def record_action(self, action, message, refresh=True):
        try:
            action()
        except (ValueError, OSError) as error:
            messagebox.showerror("Transaction", str(error), parent=self.root)
            return False
        if refresh:
            self.clear_record()
            self.view_records()
        self.record_status.configure(text=message)
        return True

    def add_record(self):
        self.record_action(lambda: self.manager.add(self.form_record()), "Transaction added and saved.")

    def update_record(self):
        self.record_action(lambda: self.manager.update(self.selected_id(), self.form_record()), "Transaction updated and saved.")

    def delete_record(self):
        try:
            row_id = self.selected_id()
        except ValueError as error:
            messagebox.showerror("Transaction", str(error), parent=self.root)
            return
        if messagebox.askyesno("Delete transaction", f"Delete transaction {row_id}?", parent=self.root):
            self.record_action(lambda: self.manager.delete(row_id), "Transaction deleted and saved.")

    def save_records(self):
        self.record_action(self.manager.save, "Records saved.", False)

    def load_records(self):
        self.record_action(self.manager.load, "Records loaded.")

    def restore_records(self):
        if messagebox.askyesno("Restore samples", "Replace editable records with the 20 samples? Existing file will be backed up.", parent=self.root):
            self.record_action(self.manager.restore_samples, "Sample records restored.")

    def search_records(self, event=None):
        self.record_matches = self.manager.search(self.record_query.get())
        self.record_offset = 0
        self.show_records()

    def view_records(self):
        self.record_query.delete(0, "end")
        self.search_records()

    def record_turn(self, change):
        self.record_offset = max(0, min(self.record_offset + change * 40, max(0, (len(self.record_matches)-1)//40*40)))
        self.show_records()

    def show_records(self):
        self.record_table.delete(*self.record_table.get_children())
        self.selected_record_id = None
        for record in self.record_matches[self.record_offset:self.record_offset + 40]:
            values = record.to_dict()
            values["amount"] = f"{record.amount:,.2f}"
            self.record_table.insert("", "end", iid=str(record.row_id), values=tuple(values.values()),
                                     tags=("fraud",) if record.fraud else ())
        n = len(self.record_matches)
        self.record_status.configure(text=f"Rows {self.record_offset+1}–{min(self.record_offset+40,n)} of {n}" if n else "No matching records")
        self.record_prev.configure(state="normal" if self.record_offset else "disabled")
        self.record_next.configure(state="normal" if self.record_offset + 40 < n else "disabled")
        s = self.manager.summary()
        self.record_summary.configure(text=f"Records: {s['count']}   |   Total: {s['total']:,.2f}   |   Average: {s['average']:,.2f}   |   Fraud labels: {s['fraud']} ({s['fraud_rate']:.1%})")
