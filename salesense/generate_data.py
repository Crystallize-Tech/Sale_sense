import pandas as pd
import numpy as np
import random

# Configuration
TOTAL_ROWS = 10000
ROWS_PER_FILE = 5000
START_YEAR = 2020
END_YEAR = 2026

COMPANIES = [
    "Nexus Dynamics", "Quantum Hardware", "AeroTech Solutions", 
    "Vanguard Systems", "Horizon Electronics", "Zenith Computing",
    "OmniCorp", "Titan Peripherals", "Starlight Audio", "Nova Displays"
]

PRODUCT_ADJECTIVES = ["Pro", "Elite", "Ultra", "Max", "Lite", "Stealth", "Cyber", "Quantum"]
PRODUCT_TYPES = ["Monitor", "Keyboard", "Processor", "GPU", "Headset", "Mouse", "Motherboard", "Tablet"]

def generate_product_name():
    return f"{random.choice(PRODUCT_ADJECTIVES)} {random.choice(PRODUCT_TYPES)} v{random.randint(1, 5)}"

def generate_dataset(num_rows, start_id):
    data = []
    
    for i in range(num_rows):
        company = random.choice(COMPANIES)
        product_name = generate_product_name()
        
        # Base sales volume and yearly growth trend
        base_sales = random.randint(100, 1500)
        growth_rate = random.uniform(-0.05, 0.25) # Between -5% decline and 25% growth
        volatility = random.uniform(0.05, 0.15)   # Random noise for the Random Forest to catch
        
        row = {
            "Product_ID": start_id + i,
            "Company_Name": company,
            "Product_Name": product_name
        }
        
        current_sales = base_sales
        for year in range(START_YEAR, END_YEAR + 1):
            # Apply growth and random market noise
            noise = current_sales * random.uniform(-volatility, volatility)
            current_sales = int(current_sales * (1 + growth_rate) + noise)
            
            # Ensure sales don't drop below zero
            if current_sales < 0: current_sales = random.randint(10, 50)
            
            row[f"Sales_{year}"] = current_sales
            
        data.append(row)
        
    return pd.DataFrame(data)

if __name__ == "__main__":
    print("Generating 10,000 records of synthetic sales data...")
    
    # Generate Part 1 (5,000 lines)
    df1 = generate_dataset(ROWS_PER_FILE, start_id=1)
    df1.to_csv("sales_dataset_part1.csv", index=False)
    print(f"Created: sales_dataset_part1.csv ({ROWS_PER_FILE} rows)")
    
    # Generate Part 2 (5,000 lines)
    df2 = generate_dataset(ROWS_PER_FILE, start_id=ROWS_PER_FILE + 1)
    df2.to_csv("sales_dataset_part2.csv", index=False)
    print(f"Created: sales_dataset_part2.csv ({ROWS_PER_FILE} rows)")
    
    print("Data generation complete. Ready for model testing.")