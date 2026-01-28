# Market Basket Analysis

A machine learning project that performs market basket analysis using Association Mining Rules and the Apriori algorithm.

## Features

- Transaction data preprocessing
- Apriori algorithm for frequent itemset mining
- Association rule generation
- Support, Confidence, and Lift metrics
- Visualization of association rules

## Results

**Frequent Itemsets (30% support):**
- Bread, Butter, Cheese, Milk (60-67% frequency)
- Common pairs: Milk+Bread (47%), Butter+Bread (40%)

**Association Rules (60% confidence):**
- Milk → Bread: 70% confidence, Lift 1.05
- Bread → Milk: 70% confidence, Lift 1.05
- Cheese → Butter: 67% confidence, Lift 1.00

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Project Structure

```
market-analysis/
├── main.py
├── requirements.txt
├── README.md
└── association_rules.png
```
