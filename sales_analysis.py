# SALES DATA ANALYSIS PROJECT
# Exploratory Data Analysis (EDA)
# ==========================================
#Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

#Load the dataset
df = pd.read_csv(
    "data/Sample - Superstore.csv",
    encoding="cp1252"
)

#Display first five rows
print("----- FIRST FIVE ROWS -----")
print(df.head())

#Check dataset dimensions
print("----- DATASET SHAPE -----")
print("Rows and Columns:", df.shape)

#Check column names
print("----- COLUMN NAMES -----")
print(df.columns.tolist())

# Check dataset information
print("----- DATASET INFORMATION -----")
df.info()

# Check missing values
print("----- MISSING VALUES -----")
print(df.isnull().sum())
print("Total Missing Values:", df.isnull().sum().sum())

#Check duplicate records
print("----- DUPLICATE RECORDS -----")
print("Duplicate Rows:", df.duplicated().sum())

#Statistical summary
print("----- STATISTICAL SUMMARY -----")
print(df.describe())

#Convert date columns
df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    format="%m/%d/%Y"
)
df["Ship Date"] = pd.to_datetime(
    df["Ship Date"],
    format="%m/%d/%Y"
)

#Check updated data types
print("----- UPDATED DATA TYPES -----")
print(df.dtypes)

#Explore product categories
print("----- PRODUCT CATEGORIES -----")
print(df["Category"].unique())
print("Number of Categories:", df["Category"].nunique())

#Explore regions
print("----- SALES REGIONS -----")
print(df["Region"].unique())
print("Number of Regions:", df["Region"].nunique())

#Final dataset check
print("----- FINAL DATASET INFORMATION -----")
df.info()
print("EDA BASIC CHECKS COMPLETED!")

# STEP 15: Create a backup of original dataset
df_original = df.copy()
print("Original dataset backup created!")

# STEP 16: Check numerical columns
print("---- NUMERICAL DATA CHECK ----")
print(df[["Sales", "Quantity", "Discount", "Profit"]].describe())

#STEP 17: Check unusual and invalid values
print("----- DATA VALIDATION -----")

# 1. Check negative profits
print("Negative Profit Records:",
      (df["Profit"] < 0).sum())

# 2. Check zero or negative sales
print("Invalid Sales Records:",
      (df["Sales"] <= 0).sum())

# 3. Check invalid quantities
print("Invalid Quantity Records:",
      (df["Quantity"] <= 0).sum())

# 4. Check discount range
print("Discounts Above 100%:",
      (df["Discount"] > 1).sum())

# 5. Check negative discounts
print("Negative Discounts:",
      (df["Discount"] < 0).sum())

# 6. Check shipping dates
print("Ship Date Before Order Date:",
      (df["Ship Date"] < df["Order Date"]).sum())

#Outlier detection for Profit and Sales
print("----- OUTLIER DETECTION FOR PROFIT-----")
# Calculate Q1 and Q3
Q1 = df["Profit"].quantile(0.25)
Q3 = df["Profit"].quantile(0.75)
# Calculate IQR
IQR = Q3 - Q1
# Calculate lower and upper bounds
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
# Identify outliers
outliers = df[
    (df["Profit"] < lower_bound) |
    (df["Profit"] > upper_bound)
]
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)
print("Number of Outliers Profit:", len(outliers))

print("-----OUTLIER DETECTION FOR SALES-----")
#Quantile Calculation
Q1_sales = df["Sales"].quantile(0.25)
Q3_sales = df["Sales"].quantile(0.75)
#Calculate IQR
IQR_sales = Q3_sales - Q1_sales
#Calculate lower and upper bounds
lower_bound_sales = Q1_sales - 1.5 * IQR_sales
upper_bound_sales = Q3_sales + 1.5 * IQR_sales
#Identify outliers
outliers_sales = df[
    (df["Sales"] < lower_bound_sales) |
    (df["Sales"] > upper_bound_sales)
]
print("Q1 Sales:", Q1_sales)
print("Q3 Sales:", Q3_sales)
print("IQR Sales:", IQR_sales)
print("Lower Bound Sales:", lower_bound_sales)
print("Upper Bound Sales:", upper_bound_sales)
print("Number of Outliers Sales:", len(outliers_sales))

print("-----PROFIT OUTLIER INVESTIGATION-----")

# Investigate Profit outliers

profit_below = df[df["Profit"] < lower_bound]
profit_above = df[df["Profit"] > upper_bound]

print("Profit below lower bound:", len(profit_below))
print("Profit above upper bound:", len(profit_above))

# Display some unusual profit records
print(profit_above[["Product Name", "Sales", "Profit"]].head(10))

print("-----SALES OUTLIER INVESTIGATION-----")
sales_below = df[df["Sales"] < lower_bound_sales]
sales_above = df[df["Sales"] > upper_bound_sales]

print("Sales below lower bound:", len(sales_below))
print("Sales above upper bound:", len(sales_above))


# Display some unusual sales records
print(sales_above[["Product Name", "Sales", "Profit"]].head(10))

# 10 biggest losses
print("TOP 10 BIGGEST LOSSES")
print(df.nsmallest(10, "Profit")
    [["Product Name", "Sales", "Profit"]]
)

# 10 highest profits
print("TOP 10 HIGHEST PROFITS")
print(df.nlargest(10, "Profit")
    [["Product Name", "Sales", "Profit"]]
)

#For Sales
print("TOP 10 HIGHEST SALES")
#TOP 10 highest sales
print(df.nlargest(10, "Sales")
    [["Product Name", "Sales", "Profit"]]
)
#Top 10 lowest sales
print("TOP 10 LOWEST SALES")
print(df.nsmallest(10, "Sales")
    [["Product Name", "Sales", "Profit"]]
)   



#Business Analysis
print("----- BUSINESS ANALYSIS -----")

#Step 1: Category wise business analysis
print("----- CATEGORY-WISE ANALYSIS -----")
category_analysis = df.groupby("Category").agg({
    "Sales": "sum",
    "Profit": "sum",
    "Quantity": "sum"
})
print(category_analysis)

# FIND CATEGORY WITH HIGHEST SALES
highest_sales_category = category_analysis["Sales"].idxmax()
print("Highest Sales Category:", highest_sales_category)

#FIND CATEGORY WITH HIGHEST PROFIT
highest_profit_category = category_analysis["Profit"].idxmax()
print("Highest Profit Category:", highest_profit_category)

#FIND CATEGORY WITH HIGHEST QUANTITY SOLD
highest_quantity_category = category_analysis["Quantity"].idxmax()
print("Highest Quantity Sold Category:", highest_quantity_category)


#Lowest Profit Category
lowest_profit_category = category_analysis["Profit"].idxmin()
print("Lowest Profit Category:", lowest_profit_category)

#Step 2: Region wise business analysis
print("----- REGION-WISE ANALYSIS -----")

region_analysis = df.groupby("Region").agg({
    "Sales": "sum",
    "Profit": "sum",
    "Quantity": "sum"
})
print(region_analysis)

#FIND REGION WITH HIGHEST SALES
highest_sales_region = region_analysis["Sales"].idxmax()
print("Highest Sales Region:", highest_sales_region)

#FIND REGION WITH HIGHEST PROFIT
highest_profit_region = region_analysis["Profit"].idxmax()
print("Highest Profit Region:", highest_profit_region)

#FIND REGION WITH HIGHEST QUANTITY SOLD
highest_quantity_region = region_analysis["Quantity"].idxmax()
print("Highest Quantity Sold Region:", highest_quantity_region)

#Lowest Profit Region
lowest_profit_region = region_analysis["Profit"].idxmin()
print("Lowest Profit Region:", lowest_profit_region)

#REGION WITH LOWEST SALES
lowest_sales_region = region_analysis["Sales"].idxmin()
print("Lowest Sales Region:", lowest_sales_region)

#STEP 3: SEGEMENT WISE ANALYSIS
print("----- SEGMENT-WISE ANALYSIS -----")

segment_analysis = df.groupby("Segment").agg({
    "Sales": "sum",
    "Profit": "sum",
    "Quantity": "sum"
})
print(segment_analysis)

#SEGMENT WITH HIGHEST SALES
highest_sales_segment = segment_analysis["Sales"].idxmax()
print("Highest Sales Segment:", highest_sales_segment)

#SEGMENT WITH HIGHEST PROFIT
highest_profit_segment = segment_analysis["Profit"].idxmax()
print("Highest Profit Segment:", highest_profit_segment)

#SEGMENT WITH HIGHEST QUANTITY SOLD
highest_quantity_segment = segment_analysis["Quantity"].idxmax()
print("Highest Quantity Sold Segment:", highest_quantity_segment)

#STEP 4: SUB-CATEGORY WISE ANALYSIS
print("----- SUB-CATEGORY-WISE ANALYSIS -----")

sub_category_analysis = df.groupby("Sub-Category").agg({
    "Sales": "sum",
    "Profit": "sum",
    "Quantity": "sum"
})
print(sub_category_analysis)

#SUB-CATEGORY WITH HIGHEST SALES
highest_sales_sub_category = sub_category_analysis["Sales"].idxmax()
print("Highest Sales Sub-Category:", highest_sales_sub_category)

#SUB-CATEGORY WITH HIGHEST PROFIT
highest_profit_sub_category = sub_category_analysis["Profit"].idxmax()
print("Highest Profit Sub-Category:", highest_profit_sub_category)

#SUB-CATEGORY WITH HIGHEST QUANTITY SOLD
highest_quantity_sub_category = sub_category_analysis["Quantity"].idxmax()
print("Highest Quantity Sold Sub-Category:", highest_quantity_sub_category)

#LOWEST PROFIT SUB-CATEGORY
lowest_profit_sub_category = sub_category_analysis["Profit"].idxmin()
print("Lowest Profit Sub-Category:", lowest_profit_sub_category)

#STEP 6: MONTHLY SALES ANALYSIS
print("----- MONTHLY SALES ANALYSIS -----")

# Extract year and month from Order Date
df["Year-Month"] = df["Order Date"].dt.to_period("M")

# Group sales by month
monthly_sales = df.groupby("Year-Month")["Sales"].sum()
print(monthly_sales)

# Find highest and lowest sales months
print("Highest Sales Month:", monthly_sales.idxmax())
print("Lowest Sales Month:", monthly_sales.idxmin())

#STEP 7:MONTHLY SALES TREND VISUALIZATION
print("----- MONTHLY SALES TREND VISUALIZATION -----")

# Convert monthly periods into timestamps
monthly_dates = monthly_sales.index.to_timestamp()

plt.figure(figsize=(14, 6))
plt.plot(
    monthly_dates,
    monthly_sales.values,
    marker="o",
    linewidth=2
)

plt.title("Monthly Sales Trend (2014-2017)")
plt.xlabel("Year")
plt.ylabel("Total Sales")

# Display only January and July labels
plt.gca().xaxis.set_major_locator(
    mdates.MonthLocator(interval=6)
)
plt.gca().xaxis.set_major_formatter(
    mdates.DateFormatter("%b %Y")
)
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# STEP 8: MONTHLY PROFIT TREND
# 1. Calculate total profit for each month
monthly_profit = df.groupby(
    df["Order Date"].dt.to_period("M")
)["Profit"].sum()

# 2. Create the graph
plt.figure(figsize=(14, 6))

# 3. Plot monthly profit
plt.plot(
    monthly_profit.index.to_timestamp(),
    monthly_profit.values,
    marker="o"
)

# 4. Add graph details
plt.title("Monthly Profit Trend (2014-2017)")
plt.xlabel("Month")
plt.ylabel("Total Profit")

# 5. Improve graph appearance
plt.grid(True)
plt.tight_layout()

# 6. Display graph
plt.show()


# STEP 9: SALES VS PROFIT ANALYSIS

# 1. Create the figure
plt.figure(figsize=(10, 6))

# 2. Create scatter plot
plt.scatter(df["Sales"], df["Profit"])

# 3. Add graph details
plt.title("Sales vs Profit Analysis")
plt.xlabel("Sales")
plt.ylabel("Profit")

# 4. Add zero-profit reference line
plt.axhline(y=0, linestyle="--")

# 5. Display grid
plt.grid(True)

# 6. Display graph
plt.tight_layout()
plt.show()



# STEP 10: SALES AND PROFIT CORRELATION
# 1. Calculate correlation
correlation = df["Sales"].corr(df["Profit"])

# 2. Display result
print("Sales-Profit Correlation:", correlation)

# 3. Interpret the result
if correlation > 0:
    print("Positive relationship between Sales and Profit")
elif correlation < 0:
    print("Negative relationship between Sales and Profit")
else:
    print("No linear correlation")



# STEP 11: OVERALL PROFIT MARGIN
print("----- OVERALL PROFIT MARGIN -----")

total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
profit_margin = (total_profit / total_sales) * 100

print("Total Sales:", total_sales)
print("Total Profit:", total_profit)
print("Overall Profit Margin:", round(profit_margin, 2), "%")

# DISCOUNT VS PROFIT ANALYSIS
print("----- DISCOUNT IMPACT ON PROFIT -----")

discount_analysis = df.groupby("Discount").agg({
    "Sales": "sum",
    "Profit": "sum",
    "Quantity": "sum"
})
print(discount_analysis)



# STEP 12: CUSTOMER ANALYSIS
print("----- TOP 10 CUSTOMERS BY SALES -----")

# Group data customer-wise and calculate total sales
customer_sales = df.groupby("Customer Name")["Sales"].sum()

# Sort customers by sales in descending order
top_10_customers = customer_sales.sort_values(ascending=False).head(10)

# Display the result
print(top_10_customers)


# STEP 13: TOP 10 CUSTOMERS BY PROFIT
print("----- TOP 10 CUSTOMERS BY PROFIT -----")

# Group customers and calculate their total profit
customer_profit = df.groupby("Customer Name")["Profit"].sum()

# Sort profit from highest to lowest
top_10_profit = customer_profit.sort_values(ascending=False).head(10)

# Display results
print(top_10_profit)


# STEP 14: TOP 10 LOSS-MAKING CUSTOMERS
print("----- TOP 10 LOSS-MAKING CUSTOMERS -----")

# Group customers and calculate total profit
customer_profit = df.groupby("Customer Name")["Profit"].sum()

# Select customers with negative profit
loss_customers = customer_profit[customer_profit < 0]

# Sort from highest loss to lowest loss
top_10_losses = loss_customers.sort_values().head(10)

# Display results
print(top_10_losses)


# STEP 15: CUSTOMER SALES CONTRIBUTION
print("----- CUSTOMER SALES CONTRIBUTION -----")

# Calculate total sales for each customer
customer_sales = df.groupby("Customer Name")["Sales"].sum()

# Calculate total sales of the business
total_sales = df["Sales"].sum()

# Calculate percentage contribution of each customer
customer_contribution = (customer_sales / total_sales) * 100
customer_contribution = customer_contribution.round(2)
# Sort contribution from highest to lowest
customer_contribution = customer_contribution.sort_values(
    ascending=False
)

# Display top 10 customers
print(customer_contribution.head(10))



# STEP 16: CUSTOMER SEGMENTATION
print("----- CUSTOMER SEGMENTATION -----")

# Calculate total sales for each customer
customer_sales = df.groupby("Customer Name")["Sales"].sum()

# Divide customers into three groups
customer_segments = pd.qcut(
    customer_sales.rank(method="first"),
    q=3,
    labels=["Low Value", "Medium Value", "High Value"]
)

# Create a customer analysis table
customer_analysis = pd.DataFrame({
    "Total Sales": customer_sales,
    "Customer Segment": customer_segments
})

# Count customers in each segment
print("CUSTOMERS IN EACH SEGMENT:")
print(customer_analysis["Customer Segment"].value_counts())

# Calculate sales generated by each segment
print("SEGMENT-WISE SALES:")
print(customer_analysis.groupby("Customer Segment", observed=True)["Total Sales"].agg(["count", "sum", "mean"]))



# STEP 17: CUSTOMER SEGMENTATION VISUALIZATION
# Calculate total sales for each segment
segment_sales = customer_analysis.groupby(
    "Customer Segment",
    observed=True
)["Total Sales"].sum()

# Create pie chart
plt.figure(figsize=(8, 8))

plt.pie(
    segment_sales,
    labels=segment_sales.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Sales Contribution by Customer Segment")
plt.show()


# STEP 18: FINAL BUSINESS SUMMARY
print("----- FINAL BUSINESS SUMMARY -----")

# Total Sales
total_sales = df["Sales"].sum()

# Total Profit
total_profit = df["Profit"].sum()

# Total Orders
total_orders = df["Order ID"].nunique()

# Total Customers
total_customers = df["Customer ID"].nunique()

# Overall Profit Margin
profit_margin = (total_profit / total_sales) * 100

print("Total Sales:", round(total_sales, 2))
print("Total Profit:", round(total_profit, 2))
print("Total Orders:", total_orders)
print("Total Customers:", total_customers)
print("Profit Margin:", round(profit_margin, 2), "%")


# FINAL KEY PERFORMANCE INDICATORS

total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
total_orders = df["Order ID"].nunique()
total_customers = df["Customer ID"].nunique()
profit_margin = (total_profit / total_sales) * 100

print("----- KEY BUSINESS METRICS -----")
print("Total Sales:", round(total_sales, 2))
print("Total Profit:", round(total_profit, 2))
print("Total Orders:", total_orders)
print("Total Customers:", total_customers)
print("Profit Margin:", round(profit_margin, 2), "%")

# AVERAGE ORDER VALUE
average_order_value = total_sales / total_orders

print("Average Order Value:", round(average_order_value, 2))


# STEP: FINAL BUSINESS INSIGHTS & RECOMMENDATIONS

print("----- BUSINESS INSIGHTS & RECOMMENDATIONS -----")

print("1. CATEGORY PERFORMANCE")
print("Technology is the highest-performing category.")
print("Furniture has the lowest profit.")

print("2. REGIONAL PERFORMANCE")
print("West region generates the highest sales and profit.")
print("South region has the lowest sales.")

print("3. CUSTOMER PERFORMANCE")
print("Consumer segment contributes the highest sales.")
print("High-value customers contribute the majority of sales.")

print("4. DISCOUNT ANALYSIS")
print("Higher discount groups show negative total profit.")
print("The business should review its discount strategy.")

print("5. FINAL RECOMMENDATIONS")
print("Focus on profitable Technology products.")
print("Review pricing and costs in Furniture.")
print("Improve sales strategies in the South region.")
print("Reward high-value and loyal customers.")
print("Avoid excessive discounts on low-margin products.")
