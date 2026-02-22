import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@st.cache_data
def load_data(path: str = "mining_block_model.csv") -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    return df


@st.cache_resource
def train_gradient_boosting(df: pd.DataFrame):
    target_col = "Profit (USD)"
    y = df[target_col].copy()

    num_cols = [
        "X",
        "Y",
        "Z",
        "Ore_Grade (%)",
        "Tonnage",
        "Ore_Value (USD/tonne)",
        "Mining_Cost (USD)",
        "Processing_Cost (USD)",
        "Waste_Flag",
    ]
    X_num = df[num_cols].copy()

    rock_types = sorted(df["Rock_Type"].dropna().unique())
    base_rock_type = rock_types[0] if len(rock_types) > 0 else None

    X_rock = pd.get_dummies(df["Rock_Type"], prefix="Rock", drop_first=True)
    rock_dummy_cols = list(X_rock.columns)

    X = pd.concat([X_num, X_rock], axis=1)

    mask = ~(X.isna().any(axis=1) | y.isna())
    X_clean = X[mask]
    y_clean = y[mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = GradientBoostingRegressor(
        n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
    )
    model.fit(X_train_s, y_train)

    y_pred_train = model.predict(X_train_s)
    y_pred_test = model.predict(X_test_s)

    metrics = {
        "train_MAE": mean_absolute_error(y_train, y_pred_train),
        "train_RMSE": np.sqrt(mean_squared_error(y_train, y_pred_train)),
        "train_R2": r2_score(y_train, y_pred_train),
        "test_MAE": mean_absolute_error(y_test, y_pred_test),
        "test_RMSE": np.sqrt(mean_squared_error(y_test, y_pred_test)),
        "test_R2": r2_score(y_test, y_pred_test),
    }

    meta = {
        "model": model,
        "scaler": scaler,
        "num_cols": num_cols,
        "rock_dummy_cols": rock_dummy_cols,
        "base_rock_type": base_rock_type,
        "X_columns": list(X.columns),
        "rock_types": rock_types,
        "metrics": metrics,
    }
    return meta


def make_feature_row(inputs: dict, meta) -> pd.DataFrame:
    num_cols = meta["num_cols"]
    rock_dummy_cols = meta["rock_dummy_cols"]
    base_rock_type = meta["base_rock_type"]
    X_columns = meta["X_columns"]

    x_num = pd.DataFrame([[inputs[col] for col in num_cols]], columns=num_cols)

    rock_row = pd.DataFrame(0, index=[0], columns=rock_dummy_cols, dtype=int)
    rock_type = inputs["Rock_Type"]
    if base_rock_type is not None and rock_type != base_rock_type:
        col_name = f"Rock_{rock_type}"
        if col_name in rock_dummy_cols:
            rock_row.loc[0, col_name] = 1

    X_row = pd.concat([x_num, rock_row], axis=1)
    X_row = X_row[X_columns]
    return X_row


def main():
    st.set_page_config(
        page_title="Прогноз прибыли блока",
        layout="centered",
    )

    # Минимальный дизайн: светло‑серый фон, синий акцент, белые карточки
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f2f4f7; /* светло‑серый фон */
            color: #1f4e79;           /* тёмно‑синий текст */
        }
        .stApp p,
        .stApp span,
        .stApp label,
        .stApp li {
            color: #1f4e79;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3 {
            color: #1f4e79; /* тёмно‑синий заголовков */
        }
        .stSidebar {
            background-color: #ffffff;
        }
        .stButton>button {
            background-color: #1f77b4;
            color: #ffffff;
            border-radius: 4px;
            border: 1px solid #1f4e79;
        }
        .stButton>button:hover {
            background-color: #1363a3;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.title("Прогноз прибыли добычи руды")
    

    df = load_data()

    # Большой крутящийся спиннер во время обучения модели
    spinner_placeholder = st.empty()
    with spinner_placeholder.container():
        st.markdown(
            """
            <div style="text-align: center; padding: 3rem;">
                <div style="border: 6px solid #e8eef4; border-top: 6px solid #1f4e79; border-radius: 50%; 
                     width: 80px; height: 80px; animation: spin 0.8s linear infinite; margin: 0 auto;"></div>
                <p style="color: #1f4e79; margin-top: 1.5rem; font-size: 1.1rem;">Обучаем модель Gradient Boosting, подождите...</p>
            </div>
            <style>@keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }</style>
            """,
            unsafe_allow_html=True,
        )
        meta = train_gradient_boosting(df)
    spinner_placeholder.empty()

    st.header("Ввод параметров блока")

    rock_types = meta["rock_types"]
    if len(rock_types) == 0:
        st.error("Не удалось определить типы породы (Rock_Type) в данных.")
        return

    col1, col2, col3 = st.columns(3)

    with col1:
        x_val = st.number_input("X", value=float(df["X"].median()))
        y_val = st.number_input("Y", value=float(df["Y"].median()))
        z_val = st.number_input("Z", value=float(df["Z"].median()))

    with col2:
        ore_grade = st.number_input(
            "Содержание руды, %",
            min_value=0.0,
            max_value=100.0,
            value=float(df["Ore_Grade (%)"].median()),
        )
        tonnage = st.number_input(
            "Тоннаж, т", min_value=0.0, value=float(df["Tonnage"].median())
        )
        ore_value = st.number_input(
            "Стоимость руды USD/т",
            min_value=0.0,
            value=float(df["Ore_Value (USD/tonne)"].median()),
        )

    with col3:
        mining_cost = st.number_input(
            "Стоимость добычи USD",
            min_value=0.0,
            value=float(df["Mining_Cost (USD)"].median()),
        )
        processing_cost = st.number_input(
            "Стоимость обработки USD",
            min_value=0.0,
            value=float(df["Processing_Cost (USD)"].median()),
        )
        waste_flag = st.selectbox("Waste_Flag", options=[0, 1], index=0)

    rock_type = st.selectbox("Тип руды", options=rock_types)

    if st.button("Предсказать прибыль"):
        inputs = {
            "X": x_val,
            "Y": y_val,
            "Z": z_val,
            "Ore_Grade (%)": ore_grade,
            "Tonnage": tonnage,
            "Ore_Value (USD/tonne)": ore_value,
            "Mining_Cost (USD)": mining_cost,
            "Processing_Cost (USD)": processing_cost,
            "Waste_Flag": int(waste_flag),
            "Rock_Type": rock_type,
        }

        X_row = make_feature_row(inputs, meta)
        X_row_s = meta["scaler"].transform(X_row)
        pred_profit = meta["model"].predict(X_row_s)[0]

        st.subheader("Результат прогноза")
        st.success(f"Прогнозная прибыль: **{pred_profit:,.2f} USD**")

        st.caption(
            "Прогноз основан на обучении Gradient Boosting на всей обучающей выборке "
            "с теми же признаками, что использовались в EDA и моделях."
        )


if __name__ == "__main__":
    main()

