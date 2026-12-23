import pandas as pd
def test_data(): d=pd.read_csv('data/customers.csv'); assert set(d.churn)=={0,1}
