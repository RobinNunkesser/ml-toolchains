# sklearn CART-Baum (Restaurant)

Trainingsdaten: 12 AIMA-Beispiele (kein train/test split)

```text
|--- Hungry <= 0.50
|   |--- Fri/Sat <= 0.50
|   |   |--- Patrons <= 0.50
|   |   |   |--- class: 0
|   |   |--- Patrons >  0.50
|   |   |   |--- class: 1
|   |--- Fri/Sat >  0.50
|   |   |--- class: 0
|--- Hungry >  0.50
|   |--- WaitEstimate <= 0.50
|   |   |--- class: 1
|   |--- WaitEstimate >  0.50
|   |   |--- Fri/Sat <= 0.50
|   |   |   |--- class: 0
|   |   |--- Fri/Sat >  0.50
|   |   |   |--- Type <= 2.50
|   |   |   |   |--- class: 1
|   |   |   |--- Type >  2.50
|   |   |   |   |--- class: 0
```

Hinweis: sklearn DecisionTreeClassifier entspricht einem CART-artigen Baum mit binären Splits.