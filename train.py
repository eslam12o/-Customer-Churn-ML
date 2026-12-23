import pandas as pd, math
# Synthetic data; simple logistic regression implemented with gradient descent.
d=pd.read_csv('data/customers.csv'); X=d[['tenure_months','monthly_spend','support_tickets']].values; y=d.churn.values
mu,sd=X.mean(0),X.std(0); X=(X-mu)/sd; w=[0.0]*3; b=0.0
for epoch in range(800):
 for xi, yi in zip(X,y):
  z=sum(a*c for a,c in zip(w,xi))+b; pred=1/(1+math.exp(-z)); err=pred-yi
  for j in range(3): w[j]-=0.05*err*xi[j]/len(y)
  b-=0.05*err/len(y)
preds=[1 if sum(a*c for a,c in zip(w,xi))+b>0 else 0 for xi in X]
acc=sum(p==t for p,t in zip(preds,y))/len(y); print(f'Training accuracy (synthetic data): {acc:.3f}'); print('Weights:',[round(x,3) for x in w])
