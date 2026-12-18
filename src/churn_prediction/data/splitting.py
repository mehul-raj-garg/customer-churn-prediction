from sklearn.model_selection import train_test_split

def split_data(data, test_size=0.2, random_state=42):
    features = [
        col for col in data.columns
        if col != 'customerID' and col != 'Churn'
    ]

    X = data[features]
    y = data['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    return X_train, X_test, y_train, y_test
