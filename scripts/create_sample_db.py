"""
Creates a sample e-commerce SQLite database for testing LocalRAG.
Run: python create_sample_db.py
"""

import sqlite3
import os
from datetime import datetime, timedelta
import random

DB_PATH = "./data/sample_ecommerce.sqlite"
os.makedirs("./data", exist_ok=True)

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

# Create tables
cur.executescript("""
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    city TEXT,
    country TEXT DEFAULT 'India',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price REAL NOT NULL,
    stock_qty INTEGER DEFAULT 0,
    sku TEXT UNIQUE
);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    status TEXT DEFAULT 'pending',
    total_amount REAL NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    shipped_at TEXT
);

CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL
);
""")

# Seed data
customers = [
    ("Priya Sharma", "priya@example.com", "Hyderabad"),
    ("Rahul Verma", "rahul@example.com", "Bangalore"),
    ("Ananya Singh", "ananya@example.com", "Mumbai"),
    ("Karthik Nair", "karthik@example.com", "Chennai"),
    ("Deepika Rao", "deepika@example.com", "Pune"),
    ("Arjun Mehta", "arjun@example.com", "Delhi"),
    ("Sneha Patel", "sneha@example.com", "Ahmedabad"),
    ("Vikram Kumar", "vikram@example.com", "Kolkata"),
]

products = [
    ("iPhone 15", "Electronics", 79999, 50, "APPL-001"),
    ("Samsung Galaxy S24", "Electronics", 64999, 75, "SAMS-001"),
    ("Nike Air Max", "Footwear", 8999, 200, "NIKE-001"),
    ("Levi's 501 Jeans", "Apparel", 3499, 150, "LEVI-001"),
    ("Kindle Paperwhite", "Electronics", 13999, 100, "AMZN-001"),
    ("Yoga Mat", "Fitness", 1299, 500, "FIT-001"),
    ("Coffee Maker", "Appliances", 4499, 80, "APPL-CM1"),
    ("Python Programming Book", "Books", 599, 300, "BOOK-001"),
    ("Wireless Headphones", "Electronics", 5999, 120, "HEAD-001"),
    ("Smart Watch", "Electronics", 14999, 60, "WTCH-001"),
]

cur.executemany("INSERT OR IGNORE INTO customers (name, email, city) VALUES (?,?,?)", customers)
cur.executemany("INSERT OR IGNORE INTO products (name, category, price, stock_qty, sku) VALUES (?,?,?,?,?)", products)

# Generate orders
statuses = ["pending", "processing", "shipped", "delivered", "cancelled"]
for cust_id in range(1, 9):
    for _ in range(random.randint(1, 5)):
        days_ago = random.randint(1, 90)
        order_date = (datetime.now() - timedelta(days=days_ago)).isoformat()
        status = random.choice(statuses)
        total = 0

        cur.execute(
            "INSERT INTO orders (customer_id, status, total_amount, created_at) VALUES (?,?,?,?)",
            (cust_id, status, 0, order_date)
        )
        order_id = cur.lastrowid

        num_items = random.randint(1, 3)
        for _ in range(num_items):
            prod_id = random.randint(1, 10)
            qty = random.randint(1, 3)
            cur.execute("SELECT price FROM products WHERE id=?", (prod_id,))
            price = cur.fetchone()[0]
            total += price * qty
            cur.execute(
                "INSERT INTO order_items (order_id, product_id, quantity, unit_price) VALUES (?,?,?,?)",
                (order_id, prod_id, qty, price)
            )

        cur.execute("UPDATE orders SET total_amount=? WHERE id=?", (total, order_id))

conn.commit()
conn.close()
print(f"✓ Sample database created: {DB_PATH}")
print("  Use connection string: sqlite:////app/data/sample_ecommerce.sqlite")
