from parsing import parsed_data

cols = data.columns
print(cols)
# Data cols: Timestamp, Q, Conductivity, NO3, Temp, Turbidity, Water level?, Dayof week, Month, source_file

def preprocess():
    df = parsed_data()

    # Cols 5-18 are numerical features
    for col in df.loc[:, ['Timestamp', 'Q', 'Conductivity', 'NO3', 'Temp', 'Turbidity', 'Level', 'Month']]:
        df[col] = pd.to_numeric(df[col], errors = 'coerce')

    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%b-%Y %H:%M')

    df.set_index('Date', inplace=True)

    feature_cols = ['Q', 'Conductivity', 'NO3', 'Temp', 'Turbidity', 'Level', 'Month']
    target_cols = feature_cols

    df = df.drop(labels=[drop_col for drop_col in list(df.columns) if drop_col not in feature_cols], axis=1)

    df.dropna(inplace=True)

    return df, feature_cols, target_cols