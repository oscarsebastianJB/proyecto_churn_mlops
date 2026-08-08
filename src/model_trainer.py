from typing import Dict, Tuple
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def entrenar_modelo(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    n_estimators: int, 
    max_depth: int
) -> Tuple[RandomForestClassifier, Dict[str, float]]:
    """Entrena un RandomForestClassifier y extrae la importancia de características."""
    
    # Construcción del estimador
    model = RandomForestClassifier(
        n_estimators=n_estimators, 
        max_depth=max_depth, 
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Importancia de variables
    feature_importances = dict(zip(X_train.columns, model.feature_importances_))
    
    print(f"[Data Scientist] Modelo entrenado exitosamente.")
    return model, feature_importances