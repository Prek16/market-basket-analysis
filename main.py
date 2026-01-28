import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import warnings
warnings.filterwarnings('ignore')

# Sample transaction data
transactions = [
    ['Milk', 'Bread', 'Butter'],
    ['Milk', 'Bread'],
    ['Milk', 'Butter', 'Cheese'],
    ['Bread', 'Butter', 'Cheese'],
    ['Milk', 'Bread', 'Butter', 'Cheese'],
    ['Milk', 'Butter'],
    ['Bread', 'Cheese'],
    ['Milk', 'Bread', 'Cheese'],
    ['Butter', 'Cheese'],
    ['Milk', 'Bread', 'Butter'],
    ['Milk', 'Cheese'],
    ['Bread', 'Butter'],
    ['Milk', 'Bread', 'Butter', 'Cheese'],
    ['Butter', 'Cheese'],
    ['Milk', 'Bread']
]

print("Transaction Data:")
for i, trans in enumerate(transactions):
    print(f"Transaction {i+1}: {trans}")

# Convert transactions to one-hot encoded DataFrame
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

print(f"\nOne-Hot Encoded Data:")
print(df.head())

# Apply Apriori algorithm
min_support = 0.3
frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)

print(f"\nFrequent Itemsets (min_support={min_support}):")
print(frequent_itemsets)

# Generate association rules
min_confidence = 0.6
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)

print(f"\nAssociation Rules (min_confidence={min_confidence}):")
if len(rules) > 0:
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
    print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])
else:
    print("No rules found with given thresholds")

# Calculate metrics
print(f"\nMetrics:")
print(f"Support: Probability of itemset occurring")
print(f"Confidence: P(consequent|antecedent)")
print(f"Lift: How much more likely consequent is given antecedent")

# Visualization
if len(rules) > 0:
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(rules['support'], rules['confidence'], 
                         s=rules['lift']*100, alpha=0.6, c=rules['lift'], cmap='viridis')
    plt.xlabel('Support')
    plt.ylabel('Confidence')
    plt.title('Association Rules - Support vs Confidence')
    plt.colorbar(scatter, label='Lift')
    plt.tight_layout()
    plt.savefig('association_rules.png')
    plt.show()
    print("\nAssociation rules plot saved as 'association_rules.png'")

# Top rules by lift
if len(rules) > 0:
    print(f"\nTop 5 Rules by Lift:")
    top_rules = rules.nlargest(5, 'lift')[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
    print(top_rules)
