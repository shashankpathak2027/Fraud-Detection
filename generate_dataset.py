import pandas as pd
import numpy as np
from faker import Faker
import random
import datetime

# Initialize libraries
fake = Faker('en_IN')
Faker.seed(42)
np.random.seed(42)
random.seed(42)

# Configuration
NUM_TRANSACTIONS = 12000  # Generate slightly more to allow for filtering/adjustments
NUM_USERS = 1000
NUM_MERCHANTS = 100

# ---------------------------------------------------------
# 1. DEFINE PROFILES
# ---------------------------------------------------------

# Merchant Categories & Amount Ranges
MERCHANT_CATEGORIES = {
    'grocery': (100, 800),
    'food': (200, 1500),
    'electronics': (5000, 40000),
    'travel': (8000, 70000),
    'luxury': (10000, 90000)
}

# Merchant Risk Distribution
# Low (70%), Medium (20%), High (10%)
MERCHANT_RISK_LEVELS = ['low', 'medium', 'high']
MERCHANT_RISK_PROBS = [0.7, 0.2, 0.1]

# User Spending Profiles
# Low (50%), Medium (30%), High (20%) - Multipliers for amounts
USER_SPEND_PROFILES = {'low': 0.8, 'medium': 1.0, 'high': 1.5}
USER_SPEND_PROBS = [0.5, 0.3, 0.2]

# Devices (Now using UUIDs for realism)
# We will assign a primary device to each user.
# But for fraud patterns (shared device), we might use a specific set of "bad" devices.

# Generate Merchants
print("Generating Merchants...")
merchants = []
for _ in range(NUM_MERCHANTS):
    cat = random.choice(list(MERCHANT_CATEGORIES.keys()))
    risk = np.random.choice(MERCHANT_RISK_LEVELS, p=MERCHANT_RISK_PROBS)
    merchants.append({
        'merchant_id': fake.uuid4(),
        'merchant_category': cat,
        'merchant_risk': risk
    })
df_merchants = pd.DataFrame(merchants)

# Generate Users
print("Generating Users...")
users = []
for _ in range(NUM_USERS):
    users.append({
        'user_id': fake.uuid4(),
        'home_city': fake.city(),
        'primary_device_id': fake.uuid4(), # Unique device per user initially
        'spend_profile': np.random.choice(list(USER_SPEND_PROFILES.keys()), p=USER_SPEND_PROBS),
        'avg_spend_factor': USER_SPEND_PROFILES[np.random.choice(list(USER_SPEND_PROFILES.keys()), p=USER_SPEND_PROBS)] # Simplified logic
    })
df_users = pd.DataFrame(users)

# Shared Fraud Device (Pattern: Shared devices across users)
SHARED_FRAUD_DEVICES = [fake.uuid4() for _ in range(5)] 

# ---------------------------------------------------------
# 2. GENERATE TRANSACTIONS
# ---------------------------------------------------------

transactions = []
current_time = datetime.datetime(2025, 1, 1, 8, 0, 0) # Start Jan 1 2025

print("Generating Transactions...")

for _ in range(NUM_TRANSACTIONS):
    # Time increment (1-20 mins)
    current_time += datetime.timedelta(minutes=random.randint(1, 20))
    
    # Pick a random user and merchant
    user = df_users.sample(1).iloc[0]
    merchant = df_merchants.sample(1).iloc[0]
    
    # Base Amount Calculation
    min_amt, max_amt = MERCHANT_CATEGORIES[merchant['merchant_category']]
    amount = round(random.uniform(min_amt, max_amt) * user['avg_spend_factor'], 2)
    
    # Defaults
    is_fraud = 0
    location = user['home_city']
    device_id = user['primary_device_id']
    payment_method = random.choice(['credit_card', 'debit_card', 'upi', 'wallet'])
    
    # ---------------------------------------------------------
    # 3. BEHAVIORAL & FRAUD LOGIC
    # ---------------------------------------------------------
    
    # Probabilistic Logic Variables
    # We want ~3-5% fraud total.
    
    rand_val = random.random()
    
    # RULE 1: High Risk Merchant Fraud
    # If merchant is high risk, higher chance of fraud
    if merchant['merchant_risk'] == 'high':
        if rand_val < 0.10: 
            is_fraud = 1
            
    # RULE 2: Late Night Patterns (1 AM - 4 AM)
    if 1 <= current_time.hour <= 4:
        if rand_val < 0.05: 
            is_fraud = 1
            
    # RULE 3: Location Mismatch (Travel)
    # 10% chance user is not in home city
    if random.random() < 0.10:
        location = fake.city()
        # If location changed AND amount is high, chance of fraud increases
        if amount > max_amt * 0.8 and random.random() < 0.3:
             is_fraud = 1
            
    # RULE 4: New Device (Unknown Device)
    # 10% chance user uses different device
    if random.random() < 0.10:
        device_id = fake.uuid4() # Brand new device
        # New device + High value = Fraud
        if amount > max_amt * 0.7:
             if random.random() < 0.3:
                 is_fraud = 1

    # RULE 5: Shared Device (Fraud Ring)
    # Small chance to use a known bad device
    if random.random() < 0.005: 
        device_id = random.choice(SHARED_FRAUD_DEVICES)
        is_fraud = 1 # Almost guaranteed fraud if using a known ring device
        amount = amount * 1.5 # Typically try to extract more

    # RULE 6: Sudden High Value (Outlier)
    # If not already fraud, small chance to make a massive purchase that is fraud
    if is_fraud == 0 and random.random() < 0.003: 
        amount = amount * 3 # Spike amount
        is_fraud = 1
        
    # RULE 7: Velocity (Rapid Transactions)
    # Triggers a "burst" of transactions
    if is_fraud == 0 and random.random() < 0.001: 
        is_fraud = 1
        
        # Add the first transaction of the burst
        transactions.append({
            'transaction_id': fake.uuid4(),
            'user_id': user['user_id'],
            'merchant_id': merchant['merchant_id'],
            'amount': amount,
            'timestamp': current_time,
            'location': location,
            'payment_method': payment_method,
            'device_id': device_id,
            'merchant_category': merchant['merchant_category'],
            'merchant_risk': merchant['merchant_risk'],
            'user_avg_spend': 'high' if user['avg_spend_factor'] > 1.0 else 'medium' if user['avg_spend_factor'] == 1.0 else 'low',
            'is_fraud': 1
        })
        
        # Add follow-up rapid transactions (2-4 more)
        for _ in range(random.randint(2, 4)):
            # Very short time interval (30-120 seconds)
            current_time += datetime.timedelta(seconds=random.randint(30, 120)) 
            transactions.append({
                'transaction_id': fake.uuid4(),
                'user_id': user['user_id'],
                'merchant_id': merchant['merchant_id'],
                'amount': round(amount * random.uniform(0.5, 1.5), 2),
                'timestamp': current_time,
                'location': location, # Same location usually
                'payment_method': payment_method,
                'device_id': device_id, # Same device
                'merchant_category': merchant['merchant_category'],
                'merchant_risk': merchant['merchant_risk'],
                'user_avg_spend': 'high' if user['avg_spend_factor'] > 1.0 else 'medium' if user['avg_spend_factor'] == 1.0 else 'low',
                'is_fraud': 1
            })
        continue # Skip the main append since we added specific ones

    # Append Main Transaction (if not skipped by burst)
    transactions.append({
        'transaction_id': fake.uuid4(),
        'user_id': user['user_id'],
        'merchant_id': merchant['merchant_id'],
        'amount': amount,
        'timestamp': current_time,
        'location': location,
        'payment_method': payment_method,
        'device_id': device_id,
        'merchant_category': merchant['merchant_category'],
        'merchant_risk': merchant['merchant_risk'],
        'user_avg_spend': 'high' if user['avg_spend_factor'] > 1.0 else 'medium' if user['avg_spend_factor'] == 1.0 else 'low',
        'is_fraud': is_fraud
    })

# ---------------------------------------------------------
# 4. FINALIZE
# ---------------------------------------------------------

df = pd.DataFrame(transactions)

# Ensure sorted by timestamp
df = df.sort_values(by='timestamp').reset_index(drop=True)

# Validation Stats
total_tx = len(df)
fraud_tx = df['is_fraud'].sum()
fraud_pct = (fraud_tx / total_tx) * 100

print("-" * 50)
print(f"DATASET GENERATED")
print(f"Total Transactions: {total_tx}")
print(f"Total Fraud: {fraud_tx}")
print(f"Fraud Percentage: {fraud_pct:.2f}%")
print("-" * 50)
print("Sample Fraud Patterns:")
print(df[df['is_fraud'] == 1].head(3)[['amount', 'merchant_category', 'device_id', 'location', 'timestamp']])
print("-" * 50)

# Validation Check
if not (1.0 <= fraud_pct <= 5.0):
    print("WARNING: Fraud percentage is outside 1-5% range. Please re-run or adjust probabilities.")
else:
    print("SUCCESS: Fraud percentage is within typical target range.")

# Save
output_file = 'synthetic_transactions.csv'
df.to_csv(output_file, index=False)
print(f"Saved to {output_file}")
