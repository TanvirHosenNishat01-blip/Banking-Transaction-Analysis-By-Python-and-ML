import json
import math
import os
import tempfile
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
CATEGORIES = ('es_barsandrestaurants', 'es_contents', 'es_fashion', 'es_food',
              'es_health', 'es_home', 'es_hotelservices', 'es_hyper', 'es_leisure',
              'es_otherservices', 'es_sportsandtoys', 'es_tech', 'es_transportation',
              'es_travel', 'es_wellnessandbeauty')
FIELDS = ('row_id', 'step', 'customer', 'merchant', 'category', 'amount', 'fraud')


class Transaction:
    def __init__(self, row_id, step, customer, merchant, category, amount, fraud):
        try:
            self.row_id = int(str(row_id).strip())
            self.step = int(str(step).strip())
            self.amount = float(amount)
            self.fraud = int(str(fraud).strip())
        except (ValueError, TypeError):
            raise ValueError('ID, day, amount and fraud label must be numeric.') from None

        self.customer = str(customer).strip() if isinstance(customer, str) else ''
        self.merchant = str(merchant).strip() if isinstance(merchant, str) else ''
        self.category = category
        if self.row_id <= 0:
            raise ValueError('Transaction ID must be positive.')
        elif not 0 <= self.step <= 179:
            raise ValueError('Day must be between 0 and 179.')
        elif not math.isfinite(self.amount) or not 0 < self.amount <= 1_000_000_000:
            raise ValueError('Amount must be positive and at most 1,000,000,000.')
        elif not self.customer or not self.merchant:
            raise ValueError('Customer and merchant IDs are required.')
        elif not (self.customer.startswith('C') and self.customer[1:].isdigit() and len(self.customer) <= 21):
            raise ValueError('Use a fictional customer ID, e.g. C1001.')
        elif not (self.merchant.startswith('M') and self.merchant[1:].isdigit() and len(self.merchant) <= 21):
            raise ValueError('Use a fictional merchant ID, e.g. M1001.')
        elif self.category not in CATEGORIES:
            raise ValueError('Select a valid category.')
        elif self.fraud not in (0, 1):
            raise ValueError('Fraud label must be 0 or 1.')

    def to_dict(self):
        return {field: getattr(self, field) for field in FIELDS}


class TransactionManager:
    def __init__(self, path=DATA_DIR / 'records.json', sample_path=DATA_DIR / 'sample_records.json'):
        self.path = Path(path)
        self.sample_path = Path(sample_path)
        self.records = []
        self.ready = False

    def read_file(self, path):
        with Path(path).open(encoding='utf-8') as file:
            data = json.load(file)
        if not isinstance(data, list):
            raise ValueError('Records file must contain a JSON list.')
        records = []
        ids = set()
        for item in data:
            if not isinstance(item, dict) or set(item) != set(FIELDS):
                raise ValueError('Invalid transaction fields in records file.')
            record = Transaction(**item)
            if record.row_id in ids:
                raise ValueError('Duplicate transaction ID in records file.')
            ids.add(record.row_id)
            records.append(record)
        return records

    def load(self):
        try:
            records = self.read_file(self.path)
        except (OSError, ValueError):
            self.ready = False
            raise
        self.records = records
        self.ready = True
        return records

    def write_file(self, records):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                             delete=False) as file:
                temp = Path(file.name)
                json.dump([r.to_dict() for r in records], file, indent=2, allow_nan=False)
                file.write('\n')
            os.replace(temp, self.path)
        finally:
            if temp is not None and temp.exists():
                temp.unlink()

    def save(self):
        self.require_ready()
        self.write_file(self.records)

    def restore_samples(self):
        records = self.read_file(self.sample_path)
        if self.path.exists():
            with tempfile.NamedTemporaryFile(prefix='records_backup_', suffix='.json',
                                             dir=self.path.parent, delete=False) as backup:
                backup.write(self.path.read_bytes())
        self.write_file(records)
        self.records = records
        self.ready = True

    def require_ready(self):
        if not self.ready:
            raise ValueError('Load records or restore samples first.')

    def get(self, row_id):
        for record in self.records:
            if record.row_id == row_id:
                return record
        raise ValueError('Transaction not found.')

    def add(self, record):
        self.require_ready()
        ids = {r.row_id for r in self.records}
        if record.row_id in ids:
            raise ValueError('Transaction ID already exists.')
        records = self.records + [record]
        self.write_file(records)
        self.records = records

    def update(self, row_id, record):
        self.require_ready()
        self.get(row_id)
        ids = {r.row_id for r in self.records if r.row_id != row_id}
        if record.row_id in ids:
            raise ValueError('Transaction ID already exists.')
        records = [record if r.row_id == row_id else r for r in self.records]
        self.write_file(records)
        self.records = records

    def delete(self, row_id):
        self.require_ready()
        self.get(row_id)
        records = [r for r in self.records if r.row_id != row_id]
        self.write_file(records)
        self.records = records

    def search(self, query=''):
        term = query.strip().lower()
        results = []
        for record in self.records:
            if not term or str(record.row_id) == term or any(
                    term in value.lower() for value in (record.customer, record.merchant, record.category)):
                results.append(record)
        return results

    def summary(self):
        total = 0.0
        fraud = 0
        categories = {}
        for record in self.records:
            total += record.amount
            fraud += record.fraud
            categories[record.category] = categories.get(record.category, 0) + 1
        count = len(self.records)
        return {'count': count, 'total': total, 'average': total / count if count else 0,
                'fraud': fraud, 'normal': count - fraud, 'fraud_rate': fraud / count if count else 0,
                'categories': categories}
