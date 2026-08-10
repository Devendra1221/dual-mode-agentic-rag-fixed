import csv
import random
from datetime import datetime, timedelta

random.seed(42)

customers = [
    "Alice Johnson", "Bob Smith", "Carol White", "David Brown", "Emma Davis",
    "Frank Miller", "Grace Wilson", "Henry Moore", "Ivy Taylor", "Jack Anderson",
    "Karen Thomas", "Leo Jackson", "Mia Harris", "Noah Martin", "Olivia Lee",
    "Paul Walker", "Quinn Hall", "Rachel Allen", "Sam Young", "Tina King",
    "Uma Scott", "Victor Green", "Wendy Baker", "Xander Nelson", "Yara Carter",
    "Zoe Mitchell", "Aaron Perez", "Bella Roberts", "Carlos Turner", "Diana Phillips",
]

products = [
    ("AcmePro X1 Headphones", 149.99),
    ("AcmeSound Mini Speaker", 59.99),
    ("Acme SmartWatch Series 3", 199.99),
    ("Acme USB-C Hub", 39.99),
    ("Acme Wireless Charger", 29.99),
    ("AcmePro X2 Headphones", 179.99),
    ("Acme Laptop Stand", 49.99),
    ("Acme Mechanical Keyboard", 89.99),
]

statuses = ["completed", "pending", "shipped", "cancelled", "refunded"]
status_weights = [0.50, 0.15, 0.20, 0.08, 0.07]

base_date = datetime(2026, 1, 1)

rows = []
for order_id in range(1001, 1201):
    customer = random.choice(customers)
    product, base_price = random.choice(products)
    quantity = random.randint(1, 3)
    amount = round(base_price * quantity, 2)
    status = random.choices(statuses, weights=status_weights)[0]
    days_offset = random.randint(0, 164)  # up to June 13 2026
    order_date = (base_date + timedelta(days=days_offset)).strftime("%Y-%m-%d")
    rows.append([order_id, customer, product, amount, status, order_date])

with open("/home/claude/rag-chatbot/data/orders.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["order_id", "customer", "product", "amount", "status", "order_date"])
    writer.writerows(rows)

print(f"Generated {len(rows)} orders")

# Print a sample
for r in rows[:5]:
    print(r)
