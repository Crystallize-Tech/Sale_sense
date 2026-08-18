import pandas as pd
import numpy as np
import random

# --- Configuration ---
FILES_TO_GENERATE = 3
ROWS_PER_FILE = 5000
START_YEAR = 2020
END_YEAR = 2026

COMPANIES = [
    "Nexus Dynamics", "Quantum Hardware", "AeroTech Solutions", 
    "Vanguard Systems", "Horizon Electronics", "Zenith Computing",
    "OmniCorp", "Titan Peripherals", "Starlight Audio", "Nova Displays",
    "Apex Innovations", "CyberDyne Systems", "Global Logistics", "Stark Industries"
]

PRODUCT_ADJECTIVES = ["Pro", "Elite", "Ultra", "Max", "Lite", "Stealth", "Cyber", "Quantum", "Apex", "Nova"]
PRODUCT_TYPES = ["Monitor", "Keyboard", "Processor", "GPU", "Headset", "Mouse", "Motherboard", "Tablet", "Server", "Router"]

def generate_product_name():
    return f"{random.choice(PRODUCT_ADJECTIVES)} {random.choice(PRODUCT_TYPES)} v{random.randint(1, 10)}"

def generate_dataset(num_rows, start_id):
    data = []
    
    for i in range(num_rows):
        company = random.choice(COMPANIES)
        product_name = generate_product_name()
        
        # Determine baseline metrics for this specific product
        current_sales = random.randint(150, 2500)
        product_volatility = random.uniform(0.05, 0.25)
        base_growth = random.uniform(-0.08, 0.18)
        
        row = {
            "Product_ID": start_id + i,
            "Company_Name": company,
            "Product_Name": product_name
        }
        
        for year in range(START_YEAR, END_YEAR + 1):
            # 15% chance of a market shock (simulates real-world supply chain issues or viral trends)
            if random.random() < 0.15:
                shock_multiplier = random.choice([0.5, 0.6, 1.5, 2.0, 3.0])
                current_sales = int(current_sales * shock_multiplier)
            else:
                # Standard compounding growth with noise
                noise = current_sales * random.uniform(-product_volatility, product_volatility)
                current_sales = int(current_sales * (1 + base_growth) + noise)
            
            # Floor limit to prevent negative sales
            if current_sales < 25: 
                current_sales = random.randint(25, 100)
                
            row[f"Sales_{year}"] = current_sales
            
        data.append(row)
        
    return pd.DataFrame(data)

if __name__ == "__main__":
    print(f"Initializing Mass Data Generation: {FILES_TO_GENERATE} files, {ROWS_PER_FILE} rows each...\n")
    
    current_id = 1
    
    for file_num in range(1, FILES_TO_GENERATE + 1):
        filename = f"sales_dataset_batch_{file_num}.csv"
        print(f"Generating {filename}...")
        
        df = generate_dataset(ROWS_PER_FILE, current_id)
        df.to_csv(filename, index=False)
        
        print(f"Success: {filename} saved to directory.")
        current_id += ROWS_PER_FILE
        
    print("\nAll datasets generated successfully. Ready for AI ingestion.")