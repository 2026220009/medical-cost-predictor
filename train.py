import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error


def main():
    # 1. 공개 데이터셋 수집 (미국 의료보험 비용 데이터셋)
    url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
    df = pd.read_csv(url)
    print(f"데이터 로드 완료: 총 {df.shape[0]}개 행, {df.shape[1]}개 열")

    # 2. 결측치 및 중복 데이터 정제
    df = df.dropna().drop_duplicates()

    # 3. 특성과 타겟 분리 (회귀 문제: 개인별 연간 의료비 charges 예측)
    X = df.drop("charges", axis=1)
    y = df["charges"]

    numeric_features = ["age", "bmi", "children"]
    categorical_features = ["sex", "smoker", "region"]

    # 4. 전처리 파이프라인 구성 (수치형 스케일링 + 범주형 원-핫 인코딩)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first"), categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 5. 다중 회귀 알고리즘 성능 비교
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    print("\n--- [1차] 기본 모델 성능 비교 ---")
    for name, reg in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", reg)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        print(f"{name:20s} | R2(정확도): {r2*100:.2f}% | MAE: ${mae:,.2f}")

    # 6. 최고 성능 모델(Gradient Boosting) 하이퍼파라미터 튜닝
    gb_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", GradientBoostingRegressor(random_state=42)),
        ]
    )

    param_grid = {
        "regressor__n_estimators": [50, 100, 150],
        "regressor__max_depth": [2, 3, 4],
        "regressor__learning_rate": [0.05, 0.1],
    }

    grid_search = GridSearchCV(
        gb_pipe, param_grid, cv=5, scoring="r2", n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    final_pred = best_model.predict(X_test)
    final_r2 = r2_score(y_test, final_pred)
    final_mae = mean_absolute_error(y_test, final_pred)
    final_rmse = root_mean_squared_error(y_test, final_pred)

    print("\n--- [2차] 하이퍼파라미터 튜닝 후 최종 모델 평가 ---")
    print(f"최적 파라미터: {grid_search.best_params_}")
    print(f"최종 R2 Score (설명력/정확도): {final_r2*100:.2f}%")
    print(f"최종 MAE (평균 절대 오차): ${final_mae:,.2f}")
    print(f"최종 RMSE (평균 제곱근 오차): ${final_rmse:,.2f}")

    # 7. joblib을 이용한 학습 모델 저장
    joblib.dump(best_model, "medical_cost_model.joblib")
    print("\n[완료] 'medical_cost_model.joblib' 파일로 모델이 저장되었습니다.")


if __name__ == "__main__":
    main()
    