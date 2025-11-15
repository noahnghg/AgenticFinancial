# Functional requirements
Fetch data from the API  
Clean up API data into a usable format  
Get sentiment score for a given set of stocks and turn it into a feature vector  
Get LSTM data from a given set of stocks and turn it into a feature vector  
Run the feature vectors through a deep layer and get a balanced portfolio as output  
Score the deep layer's portfolio with sharpe ratio as the objective function  

# Tech stack
AlphaVantage  
Pytorch  
Optional  
- Vectorbt (may be useful for buy/sell logic)  
- MLFlow (model versioning)  

# Adjustable hyperparameters
Learning rate  
Network size  
Number of stocks  
Objective function  

# Folder structure
- data/
  - llm/
    - raw/
    - processed/
  - lstm/
    - raw/
    - processed/
  - metadata/
- models/
  - llm/
    - v1/
    - v2/
  - lstm/
    - v1/
    - v2/
  - ensemble/
    - v1/
    - v2/
- src/
  - data_pipeline/
    - fetcher.py
    - cleaner.py
    - feature_builder.py
  - models/
    - llm_model.py
    - lstm_model.py
    - ensemble_model.py
  - training/
    - trainer.py
    - evaluator.py
  - utils/
    - logger.py
    - metrics.py
    - versioning.py
  - main.py
- notebooks/