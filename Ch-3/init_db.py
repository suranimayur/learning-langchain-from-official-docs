import sqlite3
import os

# Create SalesDB directory if it doesn't exist
os.makedirs("./SalesDB", exist_ok=True)

try:
    # Connect to database
    conn = sqlite3.connect("./SalesDB/sales.db")
    cursor = conn.cursor()
    
    # Create products table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS products (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        price REAL NOT NULL,
        description TEXT
    )
    """)
    
    # Check if table is empty and insert sample data
    cursor.execute("SELECT COUNT(*) FROM products")
    count = cursor.fetchone()[0]
    
    if count == 0:
        print("Inserting sample product data...")
        sample_products = [
            ("Laptop", 999.99, "High-performance laptop with 16GB RAM"),
            ("Mouse", 29.99, "Wireless optical mouse"),
            ("Keyboard", 79.99, "Mechanical gaming keyboard"),
            ("Monitor", 299.99, "27-inch 4K display"),
            ("Headphones", 149.99, "Noise-cancelling wireless headphones"),
        ]
        
        cursor.executemany(
            "INSERT INTO products (name, price, description) VALUES (?, ?, ?)",
            sample_products
        )
        print(f"✅ Inserted {len(sample_products)} sample products")
    else:
        print(f"ℹ️  Database already contains {count} products")
    
    # Commit changes
    conn.commit()
    
    # Display all products
    cursor.execute("SELECT * FROM products")
    products = cursor.fetchall()
    
    print("\n📦 Current Products in Database:")
    print("-" * 80)
    for product in products:
        print(f"ID: {product[0]} | {product[1]} - ${product[2]:.2f}")
        print(f"   Description: {product[3]}")
        print("-" * 80)
    
    print(f"\n✅ Database initialized successfully at ./SalesDB/sales.db")
    
except sqlite3.Error as e:
    print(f"❌ Database error: {e}")
except Exception as e:
    print(f"❌ Error: {e}")
finally:
    if conn:
        conn.close()
        print("🔒 Database connection closed")










