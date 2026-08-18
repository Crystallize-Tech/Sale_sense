import pandas as pd
import numpy as np
import random

# Configuration
TOTAL_ROWS = 3000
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
    return f"{random.choice(PRODUCT_ADJECTIVES)} {random.choice(PRODUCT_TYPES)} v{random.randint(1, 9)}"

def generate_gbr_dataset(num_rows):
    data = []
    
    for i in range(num_rows):
        company = random.choice(COMPANIES)
        product_name = generate_product_name()
        
        # Base setup
        current_sales = random.randint(200, 1000)
        
        row = {
            "Product_ID": i + 1,
            "Company_Name": company,
            "Product_Name": product_name
        }
        
        for year in range(START_YEAR, END_YEAR + 1):
            # Gradient Boosting loves non-linear patterns. 
            # We inject random market shocks and exponential threshold jumps here.
            
            market_shock = random.choice([True, False, False, False]) # 25% chance of a sudden market event
            
            if market_shock:
                # Sudden massive drop or massive spike (Linear regression hates this)
                multiplier = random.choice([0.4, 0.5, 1.8, 2.5])
                current_sales = int(current_sales * multiplier)
            else:
                # Standard compounding growth with high volatility noise
                growth_rate = random.uniform(-0.10, 0.35) 
                noise = current_sales * random.uniform(-0.20, 0.20)
                current_sales = int(current_sales * (1 + growth_rate) + noise)
            
            # Non-linear threshold: If a product gets too popular, it goes viral (exponential jump)
            if current_sales > 3000 and random.random() > 0.5:
                current_sales = int(current_sales * 1.5)

            # Prevent negative sales
            if current_sales < 50: 
                current_sales = random.randint(50, 150)
                
            row[f"Sales_{year}"] = current_sales
            
        data.append(row)
        
    return pd.DataFrame(data)

if __name__ == "__main__":
    print(f"Generating {TOTAL_ROWS} records optimized for Gradient Boosting analysis...")
    
    df = generate_gbr_dataset(TOTAL_ROWS)
    filename = "gbr_optimized_sales_3000.csv"
    df.to_csv(filename, index=False)
    
    print(f"Successfully created: {filename}")
    print("Upload this file to your SalesSense Dashboard to watch the Gradient Boosting Regressor dominate.")