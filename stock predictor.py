from yahooquery import Ticker
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

ticker = Ticker(input("Please put your stock ticker symbol in all CAPS: "))

df = ticker.history(period="3mo").reset_index()

df = df[['date', 'adjclose', 'volume']]

df['future_price'] = df['adjclose'].shift(-30)
df['will_go_up'] = (df['future_price'] > df['adjclose']).astype(int)

df = df.dropna()

#moving averages 5 and 10 day
df['ma5'] = df['adjclose'].rolling(window=5).mean()
df['ma10'] = df['adjclose'].rolling(window=10).mean()
df['price_change'] = df['adjclose'].pct_change()

df = df.dropna()
    
features = ['adjclose', 'volume', 'ma5', 'ma10', 'price_change']
X = df[features]
y = df['will_go_up']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)
          
y_pred = model.predict(X_test)
    
latest_data = df[features].iloc[[-1]]
future_trend = model.predict(latest_data)[0]


            
if future_trend == 1:
    print("📈 The model predicts the stock will go UP in the next month.")
else:
    print("📉 The model predicts the stock will go DOWN in the next month.")

report = classification_report(y_test, y_pred,target_names=['Bearish Accuracy', 'Bullish Accuracy'], output_dict=True, zero_division=1)

report['Overall Accuracy'] = report.pop('accuracy')

categories_to_include = ['Bearish Accuracy', 'Bullish Accuracy', 'macro avg', 'weighted avg', 'Overall Accuracy']

filtered_report = {k: v for k, v in report.items() if k in categories_to_include}
report_df = pd.DataFrame(filtered_report).T 

report_df.T.plot(kind='bar', figsize=(10,6))
plt.title('Classification Report Metrics')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.grid(axis='y')
plt.show() 