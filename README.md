EDA Task 12 – Automobile Dataset Exploratory Data Analysis
Overview
This notebook performs Exploratory Data Analysis (EDA) and data cleaning on the Automobile dataset using Python.

Tools and Libraries
Python
Pandas
NumPy
Matplotlib
Seaborn
Dataset
Source file used in the notebook: Automobile_data.csv
Initial dataset size: 205 rows × 26 columns
The notebook reads the file from /content/Automobile_data.csv (Google Colab path).
Objectives
Load and inspect the automobile dataset.
Identify missing values and their percentages.
Convert normalized-losses to numeric.
Fill missing normalized-losses using body-style medians and then the overall median.
Create risk_category and vehicle_type columns.
Summarize vehicles by body style and engine location.
Create visualizations for body style, normalized losses, engine location, and symboling.
Save the cleaned dataset as Cleaned_Automobile_Data.csv.
Notebook Code and Outputs
The following sections reproduce the code cells and the outputs stored in the notebook. Chart outputs are included as images where the notebook stored them.

Cell 1
Code

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
Output

No text output (the cell updates the DataFrame or prepares a plot).
Cell 2
Code

df = pd.read_csv("/content/Automobile_data.csv")
Output

No text output (the cell updates the DataFrame or prepares a plot).
Cell 3
Code

print(df.head())
Output

   symboling normalized-losses         make fuel-type aspiration num-of-doors  \
0          3                 ?  alfa-romero       gas        std          two   
1          3                 ?  alfa-romero       gas        std          two   
2          1                 ?  alfa-romero       gas        std          two   
3          2               164         audi       gas        std         four   
4          2               164         audi       gas        std         four   

    body-style drive-wheels engine-location  wheel-base  ...  engine-size  \
0  convertible          rwd           front        88.6  ...          130   
1  convertible          rwd           front        88.6  ...          130   
2    hatchback          rwd           front        94.5  ...          152   
3        sedan          fwd           front        99.8  ...          109   
4        sedan          4wd           front        99.4  ...          136   

   fuel-system  bore  stroke compression-ratio horsepower  peak-rpm city-mpg  \
0         mpfi  3.47    2.68               9.0        111      5000       21   
1         mpfi  3.47    2.68               9.0        111      5000       21   
2         mpfi  2.68    3.47               9.0        154      5000       19   
3         mpfi  3.19     3.4              10.0        102      5500       24   
4         mpfi  3.19     3.4               8.0        115      5500       18   

  highway-mpg  price  
0          27  13495  
1          27  16500  
2          26  16500  
3          30  13950  
4          22  17450  

[5 rows x 26 columns]
Cell 4
Code

print(df.tail())
Output

     symboling normalized-losses   make fuel-type aspiration num-of-doors  \
200         -1                95  volvo       gas        std         four   
201         -1                95  volvo       gas      turbo         four   
202         -1                95  volvo       gas        std         four   
203         -1                95  volvo    diesel      turbo         four   
204         -1                95  volvo       gas      turbo         four   

    body-style drive-wheels engine-location  wheel-base  ...  engine-size  \
200      sedan          rwd           front       109.1  ...          141   
201      sedan          rwd           front       109.1  ...          141   
202      sedan          rwd           front       109.1  ...          173   
203      sedan          rwd           front       109.1  ...          145   
204      sedan          rwd           front       109.1  ...          141   

     fuel-system  bore  stroke compression-ratio horsepower  peak-rpm  \
200         mpfi  3.78    3.15               9.5        114      5400   
201         mpfi  3.78    3.15               8.7        160      5300   
202         mpfi  3.58    2.87               8.8        134      5500   
203          idi  3.01     3.4              23.0        106      4800   
204         mpfi  3.78    3.15               9.5        114      5400   

    city-mpg highway-mpg  price  
200       23          28  16845  
201       19          25  19045  
202       18          23  21485  
203       26          27  22470  
204       19          25  22625  

[5 rows x 26 columns]
Cell 5
Code

print("Dataset Shape:", df.shape)
Output

Dataset Shape: (205, 26)
Cell 6
Code

print(df.info())
Output

<class 'pandas.core.frame.DataFrame'>
RangeIndex: 205 entries, 0 to 204
Data columns (total 26 columns):
 #   Column             Non-Null Count  Dtype  
---  ------             --------------  -----  
 0   symboling          205 non-null    int64  
 1   normalized-losses  205 non-null    object 
 2   make               205 non-null    object 
 3   fuel-type          205 non-null    object 
 4   aspiration         205 non-null    object 
 5   num-of-doors       205 non-null    object 
 6   body-style         205 non-null    object 
 7   drive-wheels       205 non-null    object 
 8   engine-location    205 non-null    object 
 9   wheel-base         205 non-null    float64
 10  length             205 non-null    float64
 11  width              205 non-null    float64
 12  height             205 non-null    float64
 13  curb-weight        205 non-null    int64  
 14  engine-type        205 non-null    object 
 15  num-of-cylinders   205 non-null    object 
 16  engine-size        205 non-null    int64  
 17  fuel-system        205 non-null    object 
 18  bore               205 non-null    object 
 19  stroke             205 non-null    object 
 20  compression-ratio  205 non-null    float64
 21  horsepower         205 non-null    object 
 22  peak-rpm           205 non-null    object 
 23  city-mpg           205 non-null    int64  
 24  highway-mpg        205 non-null    int64  
 25  price              205 non-null    object 
dtypes: float64(5), int64(5), object(16)
memory usage: 41.8+ KB
None
Cell 7
Code

df.replace('?', np.nan, inplace=True)
Output

No text output (the cell updates the DataFrame or prepares a plot).
Cell 8
Code

print(df.isnull().sum())
Output

symboling             0
normalized-losses    41
make                  0
fuel-type             0
aspiration            0
num-of-doors          2
body-style            0
drive-wheels          0
engine-location       0
wheel-base            0
length                0
width                 0
height                0
curb-weight           0
engine-type           0
num-of-cylinders      0
engine-size           0
fuel-system           0
bore                  4
stroke                4
compression-ratio     0
horsepower            2
peak-rpm              2
city-mpg              0
highway-mpg           0
price                 4
dtype: int64
Cell 9
Code

print((df.isnull().sum() / len(df)) * 100)
Output

symboling             0.00000
normalized-losses    20.00000
make                  0.00000
fuel-type             0.00000
aspiration            0.00000
num-of-doors          0.97561
body-style            0.00000
drive-wheels          0.00000
engine-location       0.00000
wheel-base            0.00000
length                0.00000
width                 0.00000
height                0.00000
curb-weight           0.00000
engine-type           0.00000
num-of-cylinders      0.00000
engine-size           0.00000
fuel-system           0.00000
bore                  1.95122
stroke                1.95122
compression-ratio     0.00000
horsepower            0.97561
peak-rpm              0.97561
city-mpg              0.00000
highway-mpg           0.00000
price                 1.95122
dtype: float64
Cell 10
Code

df['normalized-losses'] = pd.to_numeric(
    df['normalized-losses'],
    errors='coerce'
)
Output

No text output (the cell updates the DataFrame or prepares a plot).
Cell 11
Code

print(df.dtypes)
Output

symboling              int64
normalized-losses    float64
make                  object
fuel-type             object
aspiration            object
num-of-doors          object
body-style            object
drive-wheels          object
engine-location       object
wheel-base           float64
length               float64
width                float64
height               float64
curb-weight            int64
engine-type           object
num-of-cylinders      object
engine-size            int64
fuel-system           object
bore                  object
stroke                object
compression-ratio    float64
horsepower            object
peak-rpm              object
city-mpg               int64
highway-mpg            int64
price                 object
dtype: object
Cell 12
Code

df['normalized-losses'] = df.groupby('body-style')[
    'normalized-losses'
].transform(
    lambda x: x.fillna(x.median())
)
Output

No text output (the cell updates the DataFrame or prepares a plot).
Cell 13
Code

df['normalized-losses'].fillna(
    df['normalized-losses'].median(),
    inplace=True
)
Output

/tmp/ipykernel_5158/390440073.py:1: FutureWarning: A value is trying to be set on a copy of a DataFrame or Series through chained assignment using an inplace method.
The behavior will change in pandas 3.0. This inplace method will never work because the intermediate object on which we are setting values always behaves as a copy.

For example, when doing 'df[col].method(value, inplace=True)', try using 'df.method({col: value}, inplace=True)' or df[col] = df[col].method(value) instead, to perform the operation inplace on the original object.


  df['normalized-losses'].fillna(
Cell 14
Code

print(df.isnull().sum())
Output

symboling            0
normalized-losses    0
make                 0
fuel-type            0
aspiration           0
num-of-doors         2
body-style           0
drive-wheels         0
engine-location      0
wheel-base           0
length               0
width                0
height               0
curb-weight          0
engine-type          0
num-of-cylinders     0
engine-size          0
fuel-system          0
bore                 4
stroke               4
compression-ratio    0
horsepower           2
peak-rpm             2
city-mpg             0
highway-mpg          0
price                4
dtype: int64
Cell 15
Code

df['risk_category'] = df['symboling'].apply(
    lambda x: 'High Risk' if x >= 2
    else 'Medium Risk' if x >= 0
    else 'Low Risk'
)

print(df[['symboling', 'risk_category']].head())
Output

   symboling risk_category
0          3     High Risk
1          3     High Risk
2          1   Medium Risk
3          2     High Risk
4          2     High Risk
Cell 16
Code

df['vehicle_type'] = df['body-style'].apply(
    lambda x: 'Passenger Vehicle'
    if x in ['sedan', 'hatchback', 'wagon']
    else 'Other Vehicle'
)

print(df[['body-style', 'vehicle_type']].head())
Output

    body-style       vehicle_type
0  convertible      Other Vehicle
1  convertible      Other Vehicle
2    hatchback  Passenger Vehicle
3        sedan  Passenger Vehicle
4        sedan  Passenger Vehicle
Cell 17
Code

body_summary = df.groupby('body-style').agg(
    Vehicle_Count=('make', 'count'),
    Average_Normalized_Losses=('normalized-losses', 'mean'),
    Average_Symboling=('symboling', 'mean')
)

print(body_summary.round(2))
Output

             Vehicle_Count  Average_Normalized_Losses  Average_Symboling
body-style                                                              
convertible              6                     138.00               2.83
hardtop                  8                     133.12               1.88
hatchback               70                     131.64               1.59
sedan                   96                     119.42               0.33
wagon                   25                      86.72              -0.16
Cell 18
Code

engine_summary = df.groupby('engine-location').agg(
    Vehicle_Count=('make', 'count'),
    Average_Normalized_Losses=('normalized-losses', 'mean'),
    Average_Symboling=('symboling', 'mean')
)

print(engine_summary.round(2))
Output

                 Vehicle_Count  Average_Normalized_Losses  Average_Symboling
engine-location                                                             
front                      202                     120.47                0.8
rear                         3                     135.33                3.0
Cell 19
Code

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x='body-style')

plt.title('Number of Vehicles by Body Style')
plt.xlabel('Body Style')
plt.ylabel('Vehicle Count')
plt.xticks(rotation=45)

plt.show()
Output

<Figure size 800x500 with 1 Axes>
image
Output: chart displayed by the notebook.

Cell 20
Code

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x='body-style',
    y='normalized-losses',
    errorbar=None
)

plt.title('Average Normalized Losses by Body Style')
plt.xlabel('Body Style')
plt.ylabel('Average Normalized Losses')
plt.xticks(rotation=45)

plt.show()
Output

<Figure size 800x500 with 1 Axes>
image
Output: chart displayed by the notebook.

Cell 21
Code

plt.figure(figsize=(6, 5))

sns.countplot(data=df, x='engine-location')

plt.title('Vehicle Distribution by Engine Location')
plt.xlabel('Engine Location')
plt.ylabel('Vehicle Count')

plt.show()
Output

<Figure size 600x500 with 1 Axes>
image
Output: chart displayed by the notebook.

Cell 22
Code

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x='body-style',
    y='symboling'
)

plt.title('Risk Rating Distribution by Body Style')
plt.xlabel('Body Style')
plt.ylabel('Symboling')

plt.xticks(rotation=45)

plt.show()
Output

<Figure size 800x500 with 1 Axes>
image
Output: chart displayed by the notebook.

Cell 23
Code

print(df.head())

print(df.info())

print(df.isnull().sum())

df.to_csv('Cleaned_Automobile_Data.csv', index=False)

print("Automobile dataset cleaned successfully!")
Output

   symboling  normalized-losses         make fuel-type aspiration  \
0          3              138.0  alfa-romero       gas        std   
1          3              138.0  alfa-romero       gas        std   
2          1              129.0  alfa-romero       gas        std   
3          2              164.0         audi       gas        std   
4          2              164.0         audi       gas        std   

  num-of-doors   body-style drive-wheels engine-location  wheel-base  ...  \
0          two  convertible          rwd           front        88.6  ...   
1          two  convertible          rwd           front        88.6  ...   
2          two    hatchback          rwd           front        94.5  ...   
3         four        sedan          fwd           front        99.8  ...   
4         four        sedan          4wd           front        99.4  ...   

   bore  stroke  compression-ratio  horsepower peak-rpm city-mpg  highway-mpg  \
0  3.47    2.68                9.0         111     5000       21           27   
1  3.47    2.68                9.0         111     5000       21           27   
2  2.68    3.47                9.0         154     5000       19           26   
3  3.19     3.4               10.0         102     5500       24           30   
4  3.19     3.4                8.0         115     5500       18           22   

   price risk_category       vehicle_type  
0  13495     High Risk      Other Vehicle  
1  16500     High Risk      Other Vehicle  
2  16500   Medium Risk  Passenger Vehicle  
3  13950     High Risk  Passenger Vehicle  
4  17450     High Risk  Passenger Vehicle  

[5 rows x 28 columns]
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 205 entries, 0 to 204
Data columns (total 28 columns):
 #   Column             Non-Null Count  Dtype  
---  ------             --------------  -----  
 0   symboling          205 non-null    int64  
 1   normalized-losses  205 non-null    float64
 2   make               205 non-null    object 
 3   fuel-type          205 non-null    object 
 4   aspiration         205 non-null    object 
 5   num-of-doors       203 non-null    object 
 6   body-style         205 non-null    object 
 7   drive-wheels       205 non-null    object 
 8   engine-location    205 non-null    object 
 9   wheel-base         205 non-null    float64
 10  length             205 non-null    float64
 11  width              205 non-null    float64
 12  height             205 non-null    float64
 13  curb-weight        205 non-null    int64  
 14  engine-type        205 non-null    object 
 15  num-of-cylinders   205 non-null    object 
 16  engine-size        205 non-null    int64  
 17  fuel-system        205 non-null    object 
 18  bore               201 non-null    object 
 19  stroke             201 non-null    object 
 20  compression-ratio  205 non-null    float64
 21  horsepower         203 non-null    object 
 22  peak-rpm           203 non-null    object 
 23  city-mpg           205 non-null    int64  
 24  highway-mpg        205 non-null    int64  
 25  price              201 non-null    object 
 26  risk_category      205 non-null    object 
 27  vehicle_type       205 non-null    object 
dtypes: float64(6), int64(5), object(17)
memory usage: 45.0+ KB
None
symboling            0
normalized-losses    0
make                 0
fuel-type            0
aspiration           0
num-of-doors         2
body-style           0
drive-wheels         0
engine-location      0
wheel-base           0
length               0
width                0
height               0
curb-weight          0
engine-type          0
num-of-cylinders     0
engine-size          0
fuel-system          0
bore                 4
stroke               4
compression-ratio    0
horsepower           2
peak-rpm             2
city-mpg             0
highway-mpg          0
price                4
risk_category        0
vehicle_type         0
dtype: int64
Automobile dataset cleaned successfully!
Key Findings
The dataset contains 205 rows and 26 original columns.
The initial missing-value check found 41 missing normalized-losses values (20%), 2 num-of-doors, 4 each for bore and stroke, 2 each for horsepower and peak-rpm, and 4 price values.
Missing normalized-losses values were filled using the median for each body-style; any remaining values were filled with the overall median.
The body-style summary contains 5 categories: convertible, hardtop, hatchback, sedan, and wagon. Sedan has the highest count (96) and wagon the lowest (25).
The engine-location summary contains 202 front-engine and 3 rear-engine vehicles.
The notebook creates risk_category from symboling and vehicle_type from body-style.
Four plots are produced: vehicle count by body style, average normalized losses by body style, vehicle count by engine location, and symboling distribution by body style.
Final Data and Export
The final DataFrame contains 205 rows and 28 columns, including the two added columns risk_category and vehicle_type. The notebook saves it as:

Cleaned_Automobile_Data.csv

Notes
The notebook leaves missing values in num-of-doors, bore, stroke, horsepower, peak-rpm, and price; these are shown in the final missing-value output.

The notebook uses inplace=True when filling the overall median, which produces a pandas FutureWarning in the captured output. A modern equivalent is:

df['normalized-losses'] = df['normalized-losses'].fillna(
    df['normalized-losses'].median()
)
The CSV export is created when the notebook is run. It is not automatically included in this README bundle unless separately generated.
