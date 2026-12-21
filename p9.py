import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

np.random.seed(42)
v = np.random.rand(100)
y = ['Class1' if x <= 0.5 else 'Class2' for x in v[:50]] + [None]*50
df = pd.DataFrame({'Value':v, 'Label':y})

print(df.head(), df.shape, df.isnull().sum())
plt.hist(v, bins=10)
plt.show()

train, test = df[:50], df[50:]
true = ['Class1' if x <= 0.5 else 'Class2' for x in v[50:]]
acc = {}

for k in [1,2,3,4,5,20,30]:
    m = KNeighborsClassifier(k).fit(train[['Value']], train.Label)
    p = m.predict(test[['Value']])
    acc[k] = accuracy_score(true, p)*100
    test[f'Label_k{k}'] = p
    print(f"k={k}: {acc[k]:.2f}%")

print(test.head(), acc)
plt.plot(acc.keys(), acc.values(), 'o-')
plt.xlabel("K")
plt.ylabel("Accuracy (%)")
plt.grid()
plt.show()
