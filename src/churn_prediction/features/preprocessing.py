from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
def create_numerical_pipeline():
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    return num_pipeline
def create_categorical_pipeline():
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False))
    ])
    return categorical_pipeline
def create_model_pipeline(num_pipeline,numerical_cols,categorical_pipeline,categorical_cols, model):
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, numerical_cols),
        ('cat', categorical_pipeline, categorical_cols)
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])
